use std::mem::offset_of;
use std::time::Instant;

use jit_gir::{Effects, FunctionBuilder, GuestLayoutBuilder, HostFunctions, Type};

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
    let layout = layout.build();

    let mut host_functions = HostFunctions::new();
    let print_sum = host_functions.register(
        "print_sum",
        print_sum as extern "C" fn(&mut State, u32),
        Effects::NONE,
    );

    let start = Instant::now();
    let mut builder = FunctionBuilder::new(&layout, &host_functions);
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
    jit_gir::verify(builder.function(), &layout, &host_functions).expect("invalid GIR");

    let gir = start.elapsed();

    #[cfg(feature = "dump")]
    {
        println!("{layout}");
        println!("{host_functions}");
        println!("{}", builder.function().display(&host_functions));
    }

    let start = Instant::now();
    let mut lowerer = x64::Lowerer::default();
    let machine = lowerer
        .lower(builder.function(), &layout, &host_functions)
        .expect("cannot lower hello_world to x64 MIR");
    let lower = start.elapsed();

    #[cfg(feature = "dump")]
    println!("{machine}");

    let start = Instant::now();
    let mut allocator = jit_mir::LocalAllocator::default();
    let mut allocation = jit_mir::Allocation::default();

    allocator
        .allocate(machine, &x64::ALLOCATABLE_REGISTERS, &mut allocation)
        .expect("cannot allocate hello_world registers");
    let allocate = start.elapsed();

    let start = Instant::now();
    let code = x64::assemble(machine, &allocation, x64::CallingConvention::native(), None)
        .expect("cannot assemble hello_world");
    let assemble = start.elapsed();

    #[cfg(feature = "dump")]
    println!(
        "x64 func {} {{\n{}}}",
        machine.name,
        x64::disassemble(&code)
    );

    let start = Instant::now();
    let mut arena = jit_rt::CodeArena::new(code.len()).expect("cannot map code memory");
    let entry = arena.allocate(&code).expect("cannot place hello_world");
    let place = start.elapsed();

    let total = gir + lower + allocate + assemble + place;
    println!(
        "timings: gir {gir:?}, lower {lower:?}, allocate {allocate:?}, assemble {assemble:?}, place {place:?}, total {total:?}"
    );
    let entry = unsafe { std::mem::transmute::<*const u8, x64::EntryPoint>(entry) };

    let mut state = State::default();

    unsafe { entry((&raw mut state).cast(), std::ptr::null()) };

    println!("r0 = {}", state.r0);
}
