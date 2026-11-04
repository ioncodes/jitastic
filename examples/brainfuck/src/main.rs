mod frontend;
mod timings;

use std::time::Instant;

use frontend::{BrainfuckFrontend, Context, TAPE_SIZE};
use jit_gir::{BlockBuilder, Frontend, MemoryAccess, MemoryAccessCallbacks, MemoryRegion};
use timings::Timings;

const DEFAULT_PROGRAM: &[u8] = b"
>++++++++[<+++++++++>-]<.>++++[<+++++++>-]<+.+++++++..+++.>>++++++[<+++++++>-]<+
+.------------.>++++++[<+++++++++>-]<+.<.+++.------.--------.>>>++++[<++++++++>-
]<+.
";

unsafe extern "C" fn load_tape(user: *mut u8, address: u64, size: u32) -> u64 {
    let tape = unsafe { std::slice::from_raw_parts(user, TAPE_SIZE as usize) };
    let mut bytes = [0; 8];

    for (index, byte) in bytes[..size as usize].iter_mut().enumerate() {
        *byte = tape[(address as usize + index) % tape.len()];
    }

    u64::from_le_bytes(bytes)
}

unsafe extern "C" fn store_tape(user: *mut u8, address: u64, size: u32, value: u64) {
    let tape = unsafe { std::slice::from_raw_parts_mut(user, TAPE_SIZE as usize) };

    for (index, byte) in value.to_le_bytes()[..size as usize].iter().enumerate() {
        tape[(address as usize + index) % tape.len()] = *byte;
    }
}

fn main() {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();

    let mut program = match arguments.as_slice() {
        [] => DEFAULT_PROGRAM.to_vec(),
        [path] => std::fs::read(path).unwrap(),
        _ => panic!("usage: brainfuck [source.bf]"),
    };

    program.retain(|byte| b"><+-.,[]".contains(byte));

    let frontend = BrainfuckFrontend::new(&program).unwrap();
    let memory = MemoryRegion {
        base: 0,
        bytes: &program,
    };

    let mut blocks = BlockBuilder::new(&frontend, 64);
    let mut lowerer = x64::Lowerer::default();
    let mut allocator = jit_mir::LocalAllocator::default();
    let mut allocation = jit_mir::Allocation::default();
    let mut arena = jit_rt::CodeArena::new(16 << 20).expect("cannot map code memory");
    let mut cache: Vec<Option<x64::EntryPoint>> = vec![None; program.len()];

    #[cfg(feature = "dump")]
    {
        eprintln!("{}", frontend.layout());
        eprintln!("{}", frontend.host_functions());
    }

    let mut tape = vec![0u8; TAPE_SIZE as usize];
    let access = MemoryAccess::Callbacks(MemoryAccessCallbacks {
        user_context: tape.as_mut_ptr(),
        read: load_tape,
        write: store_tape,
    });
    let MemoryAccess::Callbacks(callbacks) = &access;

    let end = program.len() as u64;
    let mut context = Context::default();
    let mut timings = Timings::default();
    let started = Instant::now();

    while context.pc < end {
        let entry = *cache[context.pc as usize].get_or_insert_with(|| {
            let mut block_timings = Timings::default();

            let start = Instant::now();
            let block = blocks
                .build(&memory, context.pc)
                .unwrap_or_else(|| panic!("cannot translate command {}", context.pc));
            block_timings.gir = start.elapsed();

            #[cfg(feature = "dump")]
            eprintln!("{}", block.function.display(frontend.host_functions()));

            let start = Instant::now();
            let machine = lowerer
                .lower(block.function, frontend.layout(), frontend.host_functions())
                .expect("cannot lower brainfuck block to x64 MIR");
            block_timings.lower = start.elapsed();

            #[cfg(feature = "dump")]
            eprintln!("{machine}");

            let start = Instant::now();
            allocator
                .allocate(machine, &x64::ALLOCATABLE_REGISTERS, &mut allocation)
                .expect("cannot allocate brainfuck registers");
            block_timings.allocate = start.elapsed();

            let start = Instant::now();
            let code = x64::assemble(
                machine,
                &allocation,
                x64::CallingConvention::native(),
                Some(&access),
            )
            .expect("cannot assemble brainfuck block");
            block_timings.assemble = start.elapsed();

            #[cfg(feature = "dump")]
            eprintln!(
                "x64 func {} {{\n{}}}",
                machine.name,
                x64::disassemble(&code)
            );

            let start = Instant::now();
            let entry = arena.allocate(&code).expect("cannot place brainfuck block");
            block_timings.place = start.elapsed();

            #[cfg(feature = "dump")]
            eprintln!(
                "timings: {block_timings}
"
            );

            timings += block_timings;

            unsafe { std::mem::transmute::<*const u8, x64::EntryPoint>(entry) }
        });

        unsafe { entry((&raw mut context).cast(), callbacks) };
    }

    let elapsed = started.elapsed();
    let compiled = cache.iter().flatten().count();

    eprintln!("Compiled {end} ops into {compiled} blocks.");
    eprintln!("Compile timings: {timings}");
    eprintln!(
        "Run time: {:?} executing, {elapsed:?} total",
        elapsed - timings.total()
    );
}
