mod frontend;
mod os;

use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::time::Instant;

use frontend::{BrainfuckFrontend, Context, TAPE_SIZE};
use jit_gir::{MemoryRegion, SlotSet};
use jit_rt::{DataMemory, Direct, Fastmem, MemoryAccess, MemoryAccessCallbacks};
use x64::{Config, FaultResult, Jit};

const HALF_TAPE_SIZE: usize = TAPE_SIZE as usize / 2;

struct Tape {
    low: *mut u8,
    high: [u8; HALF_TAPE_SIZE],
}

impl Tape {
    fn new() -> Self {
        Self {
            low: os::map(TAPE_SIZE as usize, HALF_TAPE_SIZE),
            high: [0; HALF_TAPE_SIZE],
        }
    }

    fn read(&self, address: usize) -> u8 {
        if address < HALF_TAPE_SIZE {
            unsafe { self.low.add(address).read() }
        } else {
            self.high[address - HALF_TAPE_SIZE]
        }
    }

    fn write(&mut self, address: usize, value: u8) {
        if address < HALF_TAPE_SIZE {
            unsafe { self.low.add(address).write(value) };
        } else {
            self.high[address - HALF_TAPE_SIZE] = value;
        }
    }
}

impl Drop for Tape {
    fn drop(&mut self) {
        unsafe { os::unmap(self.low, TAPE_SIZE as usize) };
    }
}

const DEFAULT_PROGRAM: &[u8] = b"
>++++++++[<+++++++++>-]<.>++++[<+++++++>-]<+.+++++++..+++.>>++++++[<+++++++>-]<+
+.------------.>++++++[<+++++++++>-]<+.<.+++.------.--------.>>>++++[<++++++++>-
]<+.
";

thread_local! {
    static SIGNAL_POINTER: AtomicPtr<()> = const { AtomicPtr::new(ptr::null_mut()) };
}

fn handle_fault(instruction_address: *const u8, fault_address: *const u8) -> bool {
    let Ok(pointer) = SIGNAL_POINTER.try_with(|pointer| pointer.load(Ordering::Acquire)) else {
        return false;
    };

    let Some(jit) = (unsafe { pointer.cast::<Jit<'_, BrainfuckFrontend>>().as_ref() }) else {
        return false;
    };

    match jit.handle_fault(instruction_address, fault_address) {
        Ok(FaultResult::Handled) => true,
        Ok(FaultResult::NotOurs) => false,
        Err(_) => std::process::abort(),
    }
}

unsafe extern "C" fn read_tape(tape: *mut u8, address: u64, _size: u32) -> u64 {
    let tape = unsafe { &mut *tape.cast::<Tape>() };
    u64::from(tape.read(address as usize))
}

unsafe extern "C" fn write_tape(tape: *mut u8, address: u64, _size: u32, value: u64) {
    let tape = unsafe { &mut *tape.cast::<Tape>() };
    tape.write(address as usize, value as u8);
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

    let config = Config {
        access: MemoryAccess::Fastmem,
        pinned: SlotSet::from_iter([frontend.pointer()]),
        ..Config::default()
    };
    let mut tape = Box::new(Tape::new());
    let mut jit = Jit::new(
        frontend,
        config,
        DataMemory::Fastmem(Fastmem {
            direct: unsafe { Direct::from_raw_parts(tape.low, TAPE_SIZE as usize) },
            callbacks: MemoryAccessCallbacks {
                user_context: ptr::from_mut(&mut *tape).cast(),
                read: read_tape,
                write: write_tape,
            },
        }),
    )
    .expect("cannot create the JIT");
    os::install_fault_handler();
    let mut context = Context::default();
    let started = Instant::now();

    if jit.frontend().end() != 0 {
        SIGNAL_POINTER
            .with(|pointer| jit.run(&memory, 0, &mut context, pointer))
            .unwrap_or_else(|error| panic!("{error}"));
    }

    let elapsed = started.elapsed();

    eprintln!(
        "Compiled {} ops into {} blocks.",
        program.len(),
        jit.block_count()
    );
    eprintln!("Run time: {elapsed:?}");

    #[cfg(feature = "dump")]
    {
        let guest = jit_gir::Frontend::guest(jit.frontend());
        let mut locations: Vec<u64> = jit.locations().collect();
        locations.sort_unstable();

        eprintln!("{}", guest.layout);
        eprintln!("{}", guest.host_functions);

        for location in locations {
            let listing = jit
                .listing(&memory, location)
                .unwrap_or_else(|error| panic!("{error}"));

            eprintln!("{}", listing.gir);
            eprintln!("{}", listing.mir);
            eprintln!(
                "x64 func brainfuck_{location} {{\n{}}}\n",
                x64::disassemble_at(&listing.code, jit.code(location).unwrap().as_ptr() as u64)
            );
        }
    }
}
