mod frontend;

use std::ffi::OsString;

use frontend::BrainfuckFrontend;
use jit_gir::{BlockBuilder, Frontend, MemoryRegion};

const DEFAULT_PROGRAM: &[u8] = b"
>++++++++[<+++++++++>-]<.>++++[<+++++++>-]<+.+++++++..+++.>>++++++[<+++++++>-]<+
+.------------.>++++++[<+++++++++>-]<+.<.+++.------.--------.>>>++++[<++++++++>-
]<+.
";

fn main() {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();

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

    println!("{}", frontend.layout());
    println!("{}", frontend.host_functions());

    let end = program.len() as u64;
    let mut address = 0;
    let mut count = 0;

    while address < end {
        let block = blocks
            .build(&memory, address)
            .unwrap_or_else(|| panic!("cannot translate command {address}"));

        println!("{}", block.function.display(frontend.host_functions()));

        let machine = lowerer
            .lower(block.function, frontend.layout(), frontend.host_functions())
            .expect("cannot lower brainfuck block to x64 MIR");

        println!("{machine}");

        allocator
            .allocate(machine, &x64::ALLOCATABLE_REGISTERS, &mut allocation)
            .expect("cannot allocate brainfuck registers");

        let code = x64::assemble(machine, &allocation, x64::CallingConvention::native())
            .expect("cannot assemble brainfuck block");

        println!(
            "x64 func {} {{\n{}}}",
            machine.name,
            x64::disassemble(&code)
        );

        address = block.next_address;
        count += 1;
    }

    println!("Translated {end} ops into {count} blocks.");
}
