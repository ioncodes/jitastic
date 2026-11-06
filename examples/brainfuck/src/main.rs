mod frontend;

use std::time::Instant;

use frontend::{BrainfuckFrontend, Context, TAPE_SIZE};
use jit_gir::{MemoryRegion, SlotSet};
use jit_rt::DataMemory;
use x64::{Config, Jit};

const DEFAULT_PROGRAM: &[u8] = b"
>++++++++[<+++++++++>-]<.>++++[<+++++++>-]<+.+++++++..+++.>>++++++[<+++++++>-]<+
+.------------.>++++++[<+++++++++>-]<+.<.+++.------.--------.>>>++++[<++++++++>-
]<+.
";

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
        pinned: SlotSet::from_iter([frontend.pointer()]),
        ..Config::default()
    };
    let mut jit = Jit::new(frontend, config).expect("cannot create the JIT");
    let mut tape = vec![0u8; TAPE_SIZE as usize];
    let mut context = Context::default();
    let started = Instant::now();

    if jit.frontend().end() != 0 {
        jit.run(&memory, 0, &mut context, DataMemory::Direct(&mut tape))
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
