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
struct State {
    a: u64,
    b: u64,
}

extern "C" fn print_value(_: &mut State, value: u64) {
    println!("{value}");
}

fn main() {
    let arguments: Vec<_> = std::env::args().skip(1).collect();

    let count: u32 = match arguments.as_slice() {
        [] => 67,
        [count] => count.parse().expect("count must be a number"),
        _ => panic!("usage: fibonacci [count]"),
    };

    let mut layout = GuestLayoutBuilder::new();
    let a = layout.add_slot("a", Type::I64, offset_of!(State, a));
    let b = layout.add_slot("b", Type::I64, offset_of!(State, b));

    let mut host_functions = HostFunctions::new();
    let print_value = host_functions.register(
        "print_value",
        print_value as extern "C" fn(&mut State, u64),
        Effects::NONE,
    );

    let guest = Guest {
        layout: layout.build(),
        host_functions,
        memory: None,
    };

    let start = Instant::now();

    let mut builder = FunctionBuilder::new(&guest, Optimizations::default());
    builder.set_name("fibonacci");
    builder.set_comment(format!("Compute the first {count} Fibonacci numbers"));

    let mut current = builder.get_state(a);
    let mut next = builder.get_state(b);

    for _ in 0..count {
        builder.call(print_value, &[current]);

        let sum = builder.iadd(current, next);
        builder.comment(sum, "Next Fibonacci number");
        current = next;
        next = sum;
    }

    builder.set_state(a, current);
    builder.set_state(b, next);
    builder.exit();

    #[cfg(feature = "verify-ir")]
    jit_gir::verify(builder.function(), &guest).expect("invalid GIR");

    let gir_duration = start.elapsed();
    let start = Instant::now();

    let mut compiler: Compiler<State> =
        Compiler::new(&guest, Config::default()).expect("cannot create the compiler");
    let block = compiler
        .compile(builder.function(), &DataMemory::None)
        .expect("cannot compile fibonacci");

    let compile_duration = start.elapsed();
    let start = Instant::now();

    let mut state = State { a: 0, b: 1 };
    block.run(&mut state, DataMemory::None);

    let run_duration = start.elapsed();

    println!("timings: gir {gir_duration:?}, compile {compile_duration:?}, run {run_duration:?}");
    println!("a = {}, b = {}", state.a, state.b);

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
