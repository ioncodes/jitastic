#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <string>

#include "jitastic.hpp"

namespace jit = jitastic;

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct State {
    std::uint64_t a;
    std::uint64_t b;
};

static void print_value(State &, std::uint64_t value) noexcept {
    std::println("{}", value);
}

int main(int argc, char **argv) {
    unsigned long count = 67;

    if (argc == 2) {
        count = std::stoul(argv[1]);
    } else if (argc > 2) {
        std::println(stderr, "usage: fibonacci [count]");
        return 1;
    }

    jit::Guest guest;
    jit::Slot a = guest.slot("a", jit::Type::I64, offsetof(State, a));
    jit::Slot b = guest.slot("b", jit::Type::I64, offsetof(State, b));
    jit::HostFunctionId print = guest.host("print_value", &print_value, jit::Effects::none());

    auto start = Clock::now();

    jit::FunctionBuilder builder(guest);
    builder.name("fibonacci");
    builder.comment(std::format("Compute the first {} Fibonacci numbers", count));

    jit::Value current = builder.get(a);
    jit::Value next = builder.get(b);

    for (unsigned long index = 0; index < count; index++) {
        builder.call(print, current);

        jit::Value sum = builder.iadd(current, next);
        builder.comment(sum, "Next Fibonacci number");
        current = next;
        next = sum;
    }

    builder.set(a, current);
    builder.set(b, next);
    builder.exit();

    Milliseconds gir = Clock::now() - start;
    start = Clock::now();

    auto block = jit::Compiler<State>::create(guest).and_then([&](jit::Compiler<State> compiler) {
        return compiler.compile(builder);
    });

    if (!block) {
        std::println(stderr, "cannot compile fibonacci: {}", block.error().message);
        return 1;
    }

    Milliseconds compile = Clock::now() - start;
    start = Clock::now();

    State state{0, 1};
    (*block)(state);

    Milliseconds run = Clock::now() - start;

    std::println("timings: gir {:.3f}ms, compile {:.3f}ms, run {:.3f}ms", gir.count(), compile.count(),
                 run.count());
    std::println("a = {}, b = {}", state.a, state.b);
}
