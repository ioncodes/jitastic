<h1 align="center">jitastic</h1>

<p align="center"><em>im going to take a massive jit</em></p>

jitastic is a JIT compiler toolkit for emulators. You describe your guest's registers and memory along with the host functions it may call, translate its instructions into a small SSA IR called GIR and let jitastic optimize that IR and lower it to x86-64, AArch64 or WebAssembly. It can compile a single function for you or run a whole guest program by decoding, compiling, caching and linking blocks as execution reaches them.

jitastic is written in Rust and ships with C and C++ bindings. It runs on x86-64 and AArch64 hosts under Windows, Linux and macOS as well as on `wasm32-unknown-unknown` in the browser.

## What makes jitastic different?

jitastic is highly opinionated in the sense that it tries to keep compilation time as minimal as possible while still providing the ergonomics of a "proper" SSA IR based JIT. Optimizations are opt-in if they come with any type of non-noise performance loss. As such, jitastic's generated code may not be as fast as Cranelift and LLVM.

## How it fits together

The same few concepts appear in every API, whichever language you use.

- **Guest state** is a plain struct you own, such as your CPU's registers. Each field you care about is registered as a **slot** with a name, a type and its byte offset so that generated code can read and write it in place.
- **Host functions** are ordinary functions that generated code can call with a pointer to the guest state as their first argument. When you register one you also declare its **effects**, meaning which slots it reads or writes and whether it may leave the block. The optimizer uses them to decide which values to write back before the call and which to reload after it.
- **Guest memory** is optional. If your guest has an address space, you give jitastic its endianness and address width and choose how loads and stores reach it:
  - `Callbacks` routes every access through your read and write functions.
  - `Direct` accesses a host buffer at `base + address`.
  - `Fastmem` works like `Direct` but redirects accesses that fault, for example on a guard page or an MMIO hole, to your callbacks and patches the faulting code. You install the signal or exception handler yourself and forward faults to jitastic.
- **The builder** emits GIR, which covers constants, arithmetic, comparisons, loads and stores, state reads and writes, host calls, branches and exits.

There are two ways to put these pieces together.

1. **Compiler and Block** let you build a single function, compile it and run it as often as you like. This suits small programs and is the easiest way to get started.
2. **Jit and Frontend** are what you want for an emulator. You implement a frontend that decodes and translates your guest's instructions while the `Jit` engine compiles each block the first time execution reaches it, caches it, links it directly to its successors and keeps running until the guest exits.

## Using jitastic from Rust

### Adding the dependency

The crates are not on crates.io yet, so depend on them through git or through a path if you vendor the repository. On native hosts the `jitastic` crate is all you need.

```toml
[dependencies]
jitastic = { git = "https://github.com/ioncodes/jitastic" }
```

It picks the x86-64 or AArch64 backend for your target and re-exports its API at the crate root, so `jitastic::Compiler`, `jitastic::Jit` and the rest work the same on both. The IR and runtime crates are available as `jitastic::jit_gir` and `jitastic::jit_rt`.

For a `wasm32` host, depend on `jit-gir`, `jit-rt` and the `wasm` backend directly as described under [WebAssembly](#webassembly).

```toml
[dependencies]
jit-gir = { git = "https://github.com/ioncodes/jitastic" }
jit-rt = { git = "https://github.com/ioncodes/jitastic" }
wasm = { git = "https://github.com/ioncodes/jitastic" }
```

### Compiling a single function

This example adds `6 + 7`, stores the result in the guest state and prints it through a host function.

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

The state struct must be `#[repr(C)]` so that slot offsets stay stable. Host functions must be `extern "C"` and take `&mut State` as their first parameter.

### Running a guest program with a frontend

For a real guest you implement `jit_gir::Frontend`, which the engine calls whenever it reaches code it has not compiled yet.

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

`translate` emits the GIR for one instruction. `builder.jump(target)`, `builder.jump_if(condition, target)` and `builder.branch(condition, taken, fallthrough)` continue in another block while `builder.exit()` and `builder.exit_if(condition)` return to your code. If a block ends without a terminator, the engine calls `finish_block` with the next location.

With the frontend in place, create the engine and run it.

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

`run` keeps executing until a block exits. For self-modifying code the engine offers `precompile`, `invalidate` and `clear`, while `block_count` and `listing` let you inspect what it has compiled down to the GIR, MIR and machine code of each block. `examples/brainfuck` is a complete frontend that includes a `Fastmem` setup with fault handlers for Windows, Linux and macOS.

### Configuration

`Config` controls the engine. These are the fields you are most likely to touch:

- `access` selects the memory access mode and defaults to `Direct`.
- `pinned` keeps slots in host registers across blocks, which pays off for a hot register such as a stack or tape pointer.
- `optimizations` chooses which GIR passes run. `Optimizations::default()` enables the usual set and `Optimizations::NONE` disables all of them.
- `linking` lets compiled blocks jump to each other directly instead of returning to the dispatcher.
- `arena_capacity` and `max_block_instructions` limit the size of generated code.

### Cargo features

`jitastic` has two optional features. `verify-ir` enables `jit_gir::verify` to check a function for malformed IR and `disasm` enables `jitastic::disassemble` and `jitastic::disassemble_at` for dumping generated code. The examples forward them as `verify-ir` and `dump` and run like this.

```sh
cargo run -p hello_world --features dump
cargo run -p fibonacci --release -- 20
cargo run -p brainfuck --release -- path/to/program.bf
```

### WebAssembly

The `wasm` backend runs inside a `wasm32-unknown-unknown` module built with wasm-bindgen. It provides the `Jit` engine but not `Compiler`.

A few things differ from the native backends:

- The browser needs tail calls, SIMD and relaxed SIMD, all of which current Chromium-based browsers support.
- Link the host module with `--growable-table` so the engine can add table slots, for example by emitting `cargo:rustc-link-arg-cdylib=--growable-table` from a build script.
- Host functions and memory callbacks are called through the function table, so they keep their usual `extern "C"` signatures.
- `Direct` and `Fastmem` support guest address spaces of up to 32 bits.
- Browsers offer no fault handling, so `Fastmem` translates addresses through page tables instead. `Fastmem::page_table` covers loads and `Config::store_page_table` covers stores, falling back to the load table when it is unset. Each entry holds the host address of a guest page or `0` to send the access to your callbacks, which means clearing a page's store entry is how you catch writes to code. `Fastmem::direct` is not used.
- `pinned`, `arena_capacity` and `fault_patch_threshold` are accepted but have no effect. `listing` returns the GIR and the block's module bytes, which the `disasm` feature prints as WebAssembly text.

## Using jitastic from C and C++

The C and C++ bindings sit on top of the `jitastic-ffi` crate, which builds a static library called `jitastic.lib` with MSVC and `libjitastic.a` elsewhere. Its headers are regenerated from the Rust sources by cbindgen on every build and the generated copies are checked in under `bindings/c/include` and `bindings/cpp/include`. The CMake projects run cargo for you.

### Requirements

- CMake 3.24 or newer
- A Rust toolchain with `cargo` on your `PATH`
- A C17 compiler for the C bindings or a C++23 compiler with `std::expected` and `std::print` for the C++ bindings

### Building the bundled examples

```sh
cmake -S bindings/c -B bindings/c/build
cmake --build bindings/c/build --config Release

cmake -S bindings/cpp -B bindings/cpp/build
cmake --build bindings/cpp/build --config Release
```

This builds `fibonacci_c`, `brainfuck_c`, `fibonacci_cpp` and `brainfuck_cpp`.

### Adding jitastic to your CMake project

Pull the repository in as a subdirectory and link against `jitastic::c` or `jitastic::cpp`. The C++ project includes the C project on its own.

```cmake
cmake_minimum_required(VERSION 3.24)
project(my_emulator LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)

set(JITASTIC_CPP_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(external/jitastic/bindings/cpp jitastic)

add_executable(my_emulator src/main.cpp)
target_link_libraries(my_emulator PRIVATE jitastic::cpp)
```

For a C project, use `bindings/c`, `JITASTIC_C_EXAMPLES` and `jitastic::c` instead. If you would rather not vendor the repository, `FetchContent` works too.

```cmake
include(FetchContent)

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

### C

Every object is an opaque handle with matching `_new` and `_free` functions. Functions that can fail return a `jit_status` and `jit_last_error()` describes the most recent failure.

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

Passing `NULL` for a config or memory pointer selects the defaults. When you want to change something, start from `jit_config_default()` and build memory descriptions with `jit_memory_direct`, `jit_memory_callbacks` or `jit_memory_fastmem`. Strings returned by the `*_display` functions must be freed with `jit_string_free`.

To run a guest program, fill in a `jit_frontend` with your callbacks and a `user` pointer and then create an engine.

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

Decoded instructions travel as a `jit_instruction`, which is four `uint64_t` words you can fill however you like. `decode` reads guest code through `jit_code_read`. If your code does not live in one contiguous buffer, set the `read` callback of `jit_code_source` instead of `bytes`. `bindings/c/examples/brainfuck.c` shows a complete frontend.

### C++

The C++ wrapper lives in the `jitastic` namespace and manages every handle with RAII. Fallible calls return `jitastic::Result<T>`, an alias for `std::expected<T, jitastic::Error>`. Host functions are registered with their real signature so the parameter types can be deduced. They must take the state by reference and be `noexcept`.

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

A frontend is any class that satisfies the `jitastic::Frontend` concept by declaring `State` and `Decoded` types and providing `decode`, `next`, `ends_block`, `translate` and `finish_block`. `begin_block` and `write_location` are optional and picked up automatically when present. `Decoded` must be trivially copyable and at most 32 bytes because it travels through the C ABI as a `jit_instruction`.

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

`bindings/cpp/examples/brainfuck.cpp` is the full version of this example.
