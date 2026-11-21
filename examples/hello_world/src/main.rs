#[cfg(target_arch = "aarch64")]
use arm64 as backend;
#[cfg(target_arch = "x86_64")]
use x64 as backend;

use std::mem::offset_of;
use std::time::Instant;

use backend::{Compiler, Config};
use jit_gir::{
    Effects, FunctionBuilder, Guest, GuestLayoutBuilder, HostFunctions, Optimizations, Type,
};
use jit_rt::DataMemory;

#[repr(C)]
#[derive(Default)]
struct State {
    r0: u32,
}

extern "C" fn print_sum(_: &mut State, sum: u32) {
    println!("{sum}");
}

fn main() {
    let mut layout = GuestLayoutBuilder::new();
    let r0 = layout.add_slot("r0", Type::I32, offset_of!(State, r0));

    let mut host_functions = HostFunctions::new();
    let print_sum = host_functions.register(
        "print_sum",
        print_sum as extern "C" fn(&mut State, u32),
        Effects::NONE,
    );

    let guest = Guest {
        layout: layout.build(),
        host_functions,
        memory: None,
    };

    let start = Instant::now();
    let mut builder = FunctionBuilder::new(&guest, Optimizations::default());
    builder.set_name("hello_world");
    builder.set_comment("Compute 6 + 7 and write the result to r0");

    let a = builder.iconst(Type::I32, 6);
    let b = builder.iconst(Type::I32, 7);

    let sum = builder.iadd(a, b);
    builder.comment(sum, "Sum of the operands");
    builder.set_state(r0, sum);

    builder.call(print_sum, &[sum]);

    builder.exit();

    #[cfg(feature = "verify-ir")]
    jit_gir::verify(builder.function(), &guest).expect("invalid GIR");

    let gir = start.elapsed();

    let start = Instant::now();
    let config = Config {
        arena_capacity: 4096,
        ..Config::default()
    };
    let mut compiler: Compiler<State> =
        Compiler::new(&guest, config).expect("cannot create the compiler");
    let block = compiler
        .compile(builder.function(), &DataMemory::None)
        .expect("cannot compile hello_world");
    let compile = start.elapsed();

    println!("timings: gir {gir:?}, compile {compile:?}");

    let mut state = State::default();
    block.run(&mut state, DataMemory::None);

    println!("r0 = {}", state.r0);

    #[cfg(feature = "dump")]
    {
        println!("{}", guest.layout);
        println!("{}", guest.host_functions);
        println!("{}", builder.function().display(&guest.host_functions));
        println!("{}", compiler.machine());
        println!(
            "jit func {} {{\n{}}}",
            compiler.machine().name,
            backend::disassemble(block.code())
        );
    }
}
