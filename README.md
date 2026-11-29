<h1 align="center">jitastic</h1>

<p align="center"><em>im going to take a massive jit</em></p>

jitastic is a JIT compiler toolkit for emulators. You describe your guest's state, memory and host functions, translate its instructions into a small SSA IR called GIR, and let jitastic optimize and lower it to native machine code or WebAssembly.

Written in Rust with C and C++ bindings, it runs on x86-64 and AArch64 (Windows, Linux and macOS) as well as `wasm32-unknown-unknown` in the browser.

## What makes jitastic different?

jitastic prioritizes fast compilation while still providing the ergonomics of a proper SSA IR. Any optimization pass with a measurable compile-time cost is opt-in, so jitastic's generated code may not be as fast as code from Cranelift or LLVM.

## How it fits together

- **Guest state** is a plain struct you own, such as your CPU's registers. Each field you care about is registered as a **slot** with a name, a type and its byte offset so that generated code can read and write it in place.
- **Host functions** are ordinary functions that generated code can call with the guest state as their first argument. When you register one, you also declare its **effects**, meaning which slots it reads or writes and whether it may leave the block. The optimizer uses these effects to decide which values to write back before the call and which to reload after it.
- **Guest memory** is optional. If your guest has an address space, you give jitastic its endianness and address width and choose how loads and stores reach it:
  - `Callbacks` routes every access through your read and write functions.
  - `Direct` accesses a host buffer at `base + address`.
  - `Fastmem` works like `Direct` but redirects accesses that fault (for example, on a guard page or an MMIO hole) to your callbacks and patches the faulting code. You install the signal or exception handler yourself and forward faults to jitastic.
- **The builder** emits GIR, which covers constants, arithmetic, comparisons, loads and stores, state reads and writes, host calls, branches, and exits.

Two APIs sit on top of these pieces:

1. **Compiler and Block** compile a single function you can run repeatedly.
2. **Jit and Frontend** run a whole guest program: your frontend decodes and translates instructions, while the engine compiles, caches and links blocks on demand until the guest exits.

## Using jitastic from Rust

### Adding the dependency

The crates are not on crates.io yet, so depend on them via git or a local path. On native hosts the `jitastic` crate is all you need:

```toml
[dependencies]
jitastic = { git = "https://github.com/ioncodes/jitastic" }
```

It selects the native backend for your target and re-exports its API at the crate root alongside `jitastic::jit_gir` and `jitastic::jit_rt`.

For `wasm32` hosts (see [WebAssembly](#webassembly)):

```toml
[dependencies]
jit-gir = { git = "https://github.com/ioncodes/jitastic" }
jit-rt = { git = "https://github.com/ioncodes/jitastic" }
wasm = { git = "https://github.com/ioncodes/jitastic" }
```

### Compiling a single function

The state struct must be `#[repr(C)]` so slot offsets stay stable. Host functions must be `extern "C"` and take `&mut State` as their first parameter.

```rust
use std::mem::offset_of;

use jitastic::jit_gir::{
    Effects, FunctionBuilder, Guest, GuestLayoutBuilder, HostFunctions, Optimizations, Type,
};
use jitastic::jit_rt::DataMemory;
use jitastic::{Compiler, Config};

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

    let mut builder = FunctionBuilder::new(&guest, Optimizations::default());
    let a = builder.iconst(Type::I32, 6);
    let b = builder.iconst(Type::I32, 7);
    let sum = builder.iadd(a, b);
    builder.set_state(r0, sum);
    builder.call(print_sum, &[sum]);
    builder.exit();

    let mut compiler: Compiler<State> =
        Compiler::new(&guest, Config::default()).expect("cannot create the compiler");
    let block = compiler
        .compile(builder.function(), &DataMemory::None)
        .expect("cannot compile");

    let mut state = State::default();
    block.run(&mut state, DataMemory::None);

    assert_eq!(state.r0, 13);
}
```

### Running a guest program with a frontend

Implement `jit_gir::Frontend` to decode and translate guest instructions on demand:

```rust
impl Frontend for MyFrontend {
    type State = Cpu;
    type Location = u64;
    type Decoded = Instruction;

    fn guest(&self) -> &Guest { /* the guest description */ }
    fn decode(&self, memory: &dyn GuestMem, at: u64) -> Option<Instruction> { /* read and decode */ }
    fn next(&self, at: u64, instruction: &Instruction) -> Option<u64> { /* fallthrough address */ }
    fn ends_block(&self, instruction: &Instruction) -> bool { /* branches, traps, ... */ }
    fn begin_block(&mut self, builder: &mut FunctionBuilder, at: u64) { /* optional */ }
    fn translate(&mut self, builder: &mut FunctionBuilder, instruction: &Instruction, at: u64) { /* emit GIR */ }
    fn finish_block(&mut self, builder: &mut FunctionBuilder, next: u64) { /* jump or exit */ }
    fn write_location(&self, state: &mut Cpu, at: u64) { /* store the guest PC */ }
}
```

`builder.jump(target)`, `builder.jump_if(condition, target)` and `builder.branch(condition, taken, fallthrough)` continue in another block, while `builder.exit()` and `builder.exit_if(condition)` return to your code. If a block ends without a terminator, the engine calls `finish_block` with the next location.

Create the engine and run it:

```rust
use jitastic::jit_gir::MemoryRegion;
use jitastic::jit_rt::{DataMemory, Direct};
use jitastic::{Config, Jit};

let code = MemoryRegion { base: 0, bytes: &program };
let mut ram = vec![0u8; 0x10000 + 8];

let mut jit = Jit::new(frontend, Config::default(), DataMemory::Direct(Direct::new(&mut ram)))
    .expect("cannot create the JIT");

let mut cpu = Cpu::default();
jit.run(&code, entry_point, &mut cpu)?;
```

For self-modifying code, the engine offers `precompile`, `invalidate` and `clear`, while `block_count` and `listing` let you inspect what it has compiled, down to the GIR, machine IR (MIR) and machine code of each block. `examples/brainfuck` is a complete frontend that includes a `Fastmem` setup with fault handlers for Windows, Linux and macOS.

### Configuration

Key `Config` fields:

- `access` selects the memory access mode and defaults to `Direct`.
- `pinned` keeps slots in host registers across blocks (useful for hot registers such as a stack or tape pointer).
- `optimizations` chooses which GIR passes run (`Optimizations::default()` or `Optimizations::NONE`).
- `linking` lets compiled blocks jump to each other directly instead of returning to the dispatcher.
- `arena_capacity` and `max_block_instructions` limit the size of generated code.

### Cargo features

`jitastic` has two optional features: `verify-ir` enables `jit_gir::verify` to validate IR, and `disasm` enables `jitastic::disassemble` and `jitastic::disassemble_at` to disassemble generated code. The examples forward them as `verify-ir` and `dump`:

```sh
cargo run -p hello_world --features dump
cargo run -p fibonacci --release -- 20
cargo run -p brainfuck --release -- path/to/program.bf
```

### WebAssembly

The `wasm` backend runs inside a `wasm32-unknown-unknown` module built with wasm-bindgen. It provides the `Jit` engine but not `Compiler`.

Differences from native backends:

- Requires tail calls, SIMD and relaxed SIMD (supported in Chromium-based browsers).
- Link the host module with `--growable-table` so the engine can add table slots, for example by emitting `cargo:rustc-link-arg-cdylib=--growable-table` from a build script.
- Host functions and memory callbacks are called through the function table, so they keep their usual `extern "C"` signatures.
- `Direct` and `Fastmem` support guest address spaces of up to 32 bits.
- Browsers offer no fault handling, so `Fastmem` translates addresses through page tables instead. `Fastmem::page_table` covers loads and `Config::store_page_table` covers stores, falling back to the load table when unset. Each entry holds the host address of a guest page or `0` to send the access to your callbacks, so clearing a page's store entry lets you catch writes to code. `Fastmem::direct` is not used.
- `pinned`, `arena_capacity` and `fault_patch_threshold` are accepted but have no effect. `listing` returns the GIR and the block's module bytes, which the `disasm` feature prints as WebAssembly text.

## Using jitastic from C and C++

The C and C++ bindings wrap the `jitastic-ffi` static library, with headers under `bindings/c/include` and `bindings/cpp/include` (regenerated via cbindgen on build). The CMake projects invoke cargo automatically.

### Requirements

- CMake 3.24 or newer
- A Rust toolchain with `cargo` on your `PATH`
- A C17 compiler (C) or a C++23 compiler with `std::expected` and `std::print` (C++)

### Building the bundled examples

```sh
cmake -S bindings/c -B bindings/c/build
cmake --build bindings/c/build --config Release

cmake -S bindings/cpp -B bindings/cpp/build
cmake --build bindings/cpp/build --config Release
```

This builds `fibonacci_c`, `brainfuck_c`, `fibonacci_cpp` and `brainfuck_cpp`.

### Adding jitastic to your CMake project

Pull jitastic in with `FetchContent` and link against `jitastic::cpp` (which includes `jitastic::c` automatically):

```cmake
include(FetchContent)

set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
set(JITASTIC_CPP_EXAMPLES OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    jitastic
    GIT_REPOSITORY https://github.com/ioncodes/jitastic
    GIT_TAG master
    SOURCE_SUBDIR bindings/cpp
)
FetchContent_MakeAvailable(jitastic)

target_link_libraries(my_emulator PRIVATE jitastic::cpp)
```

For C, use `bindings/c`, `JITASTIC_C_EXAMPLES` and `jitastic::c` instead.

### C

Every object is an opaque handle with matching `_new` and `_free` functions. Functions that can fail return a `jit_status`, and `jit_last_error()` describes the most recent failure.

```c
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "jitastic.h"

typedef struct state {
    uint32_t r0;
} state;

static void print_sum(state *self, uint32_t sum) {
    (void)self;
    printf("%u\n", sum);
}

static void check(jit_status status, const char *what) {
    if (status != JIT_STATUS_OK) {
        fprintf(stderr, "cannot %s: %s\n", what, jit_last_error());
        exit(EXIT_FAILURE);
    }
}

int main(void) {
    jit_guest *guest = jit_guest_new();
    jit_slot r0 = jit_guest_add_slot(guest, "r0", JIT_TYPE_I32, offsetof(state, r0));

    const jit_type parameters[] = {JIT_TYPE_I32};
    jit_host_function print = jit_guest_add_host(guest, "print_sum", (jit_host_fn)print_sum,
                                                 parameters, 1, JIT_TYPE_VOID, jit_effects_none());

    jit_builder *builder = jit_builder_new(guest, NULL);
    jit_value a = jit_iconst(builder, JIT_TYPE_I32, 6);
    jit_value b = jit_iconst(builder, JIT_TYPE_I32, 7);
    jit_value sum = jit_iadd(builder, a, b);
    jit_set_state(builder, r0, sum);
    jit_call(builder, print, &sum, 1);
    jit_exit(builder);

    jit_compiler *compiler;
    check(jit_compiler_new(guest, NULL, sizeof(state), &compiler), "create the compiler");

    jit_block *block;
    check(jit_compile(compiler, builder, NULL, &block), "compile");

    state context = {0};
    jit_block_run(block, &context, NULL);

    jit_block_free(block);
    jit_compiler_free(compiler);
    jit_builder_free(builder);
    jit_guest_free(guest);

    return EXIT_SUCCESS;
}
```

Passing `NULL` for a config or memory pointer selects the defaults. To customize them, start from `jit_config_default()` and build memory descriptions with `jit_memory_direct`, `jit_memory_callbacks` or `jit_memory_fastmem`. Strings returned by the `*_display` functions must be freed with `jit_string_free`.

To run a guest program, fill in a `jit_frontend` with your callbacks and a `user` pointer, then create an engine:

```c
const jit_frontend callbacks = {
    .user = &my_frontend,
    .decode = decode,
    .next = next,
    .ends_block = ends_block,
    .translate = translate,
    .finish_block = finish_block,
    .begin_block = begin_block,
    .write_location = write_location,
};

jit_engine *engine;
check(jit_engine_new(guest, &callbacks, &config, &memory, sizeof(cpu), &engine), "create the JIT");

const jit_code_source code = {.bytes = program, .length = program_length};
check(jit_run(engine, &code, entry_point, &cpu), "run");

jit_engine_free(engine);
```

Decoded instructions travel as a `jit_instruction` (four user-defined `uint64_t` words). `decode` reads guest code through `jit_code_read`. If your code does not live in one contiguous buffer, set the `read` callback of `jit_code_source` instead of `bytes`. `bindings/c/examples/brainfuck.c` shows a complete frontend.

### C++

The C++ wrapper lives in the `jitastic` namespace, manages handles with RAII and returns `jitastic::Result<T>` (`std::expected<T, jitastic::Error>`) from fallible calls. Host functions deduce parameter types from their signature, and must take the state by reference and be `noexcept`.

```cpp
#include <cstddef>
#include <cstdint>
#include <print>

#include "jitastic.hpp"

namespace jit = jitastic;

struct State {
    std::uint32_t r0;
};

static void print_sum(State &, std::uint32_t sum) noexcept {
    std::println("{}", sum);
}

int main() {
    jit::Guest guest;
    jit::Slot r0 = guest.slot("r0", jit::Type::I32, offsetof(State, r0));
    jit::HostFunctionId print = guest.host("print_sum", &print_sum, jit::Effects::none());

    jit::FunctionBuilder builder(guest);
    jit::Value sum = builder.iadd(builder.iconst(jit::Type::I32, 6), builder.iconst(jit::Type::I32, 7));
    builder.set(r0, sum);
    builder.call(print, sum);
    builder.exit();

    auto compiler = jit::Compiler<State>::create(guest);

    if (!compiler) {
        std::println(stderr, "cannot create the compiler: {}", compiler.error().message);
        return 1;
    }

    auto block = compiler->compile(builder);

    if (!block) {
        std::println(stderr, "cannot compile: {}", block.error().message);
        return 1;
    }

    State state{};
    (*block)(state);
}
```

A frontend is any class satisfying `jitastic::Frontend`: declare `State` and `Decoded` types and provide `decode`, `next`, `ends_block`, `translate` and `finish_block` (`begin_block` and `write_location` are optional). `Decoded` must be trivially copyable and at most 32 bytes because it crosses the C ABI as a `jit_instruction`.

```cpp
jit::Config config = jit::Config::defaults();
config.pinned = jit::SlotSet::of({frontend.stack_pointer()});

std::vector<std::uint8_t> ram(0x10000 + 8);
jit::DataMemory memory = jit::DataMemory::direct(ram);

auto engine = jit::Jit<MyFrontend>::create(guest, std::move(frontend), config, &memory);
auto code = jit::CodeSource::from_bytes(program);

if (auto ran = engine->run(code, entry_point, cpu); !ran) {
    std::println(stderr, "cannot run: {}", ran.error().message);
}
```

`bindings/cpp/examples/brainfuck.cpp` shows a complete frontend.
