#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "jitastic.hpp"

namespace jit = jitastic;

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

constexpr std::uint32_t TAPE_SIZE = 65'536;

constexpr std::string_view DEFAULT_PROGRAM =
    ">++++++++[<+++++++++>-]<.>++++[<+++++++>-]<+.+++++++..+++.>>++++++[<+++++++>-]<+"
    "+.------------.>++++++[<+++++++++>-]<+.<.+++.------.--------.>>>++++[<++++++++>-"
    "]<+.";

struct Context {
    std::uint32_t pointer;
    std::uint64_t pc;
};

enum class Kind : std::uint8_t { Move, Add, Output, Input, Loop };

struct Command {
    Kind kind;
    jit::Opcode opcode;
    jit::Condition condition;
    std::uint64_t target;
};

static void write_byte(Context &, std::uint32_t value) noexcept {
    std::putchar(static_cast<std::uint8_t>(value));
}

static std::uint32_t read_byte(Context &) noexcept {
    int byte = std::getchar();
    return byte == EOF ? 0 : static_cast<std::uint32_t>(byte);
}

class Brainfuck {
public:
    using State = Context;
    using Decoded = Command;

    Brainfuck(std::vector<std::uint64_t> targets, jit::Guest &guest)
        : targets_(std::move(targets)), end_(targets_.size()),
          pointer_(guest.slot("pointer", jit::Type::I32, offsetof(Context, pointer))),
          pc_(guest.slot("pc", jit::Type::I64, offsetof(Context, pc))) {
        jit::Effects effects = jit::Effects::none();
        effects.reads = jit::SlotSet::all();

        write_byte_ = guest.host("write_byte", &write_byte, effects);
        read_byte_ = guest.host("read_byte", &read_byte, effects);
        guest.memory(jit::Endian::Little, 16);
    }

    jit::Slot pointer() const noexcept { return pointer_; }
    std::uint64_t end() const noexcept { return end_; }

    std::optional<Command> decode(jit::Code code, std::uint64_t at) const {
        auto byte = code.read<std::uint8_t>(at);

        if (!byte) {
            return std::nullopt;
        }

        switch (*byte) {
        case '>':
            return Command{Kind::Move, jit::Opcode::Iadd};
        case '<':
            return Command{Kind::Move, jit::Opcode::Isub};
        case '+':
            return Command{Kind::Add, jit::Opcode::Iadd};
        case '-':
            return Command{Kind::Add, jit::Opcode::Isub};
        case '.':
            return Command{Kind::Output};
        case ',':
            return Command{Kind::Input};
        case '[':
            return Command{Kind::Loop, {}, jit::Condition::Eq, targets_[at]};
        case ']':
            return Command{Kind::Loop, {}, jit::Condition::Ne, targets_[at]};
        default:
            return std::nullopt;
        }
    }

    std::optional<std::uint64_t> next(std::uint64_t at, const Command &) const { return at + 1; }

    bool ends_block(const Command &command) const { return command.kind == Kind::Loop; }

    void begin_block(jit::BuilderRef builder, std::uint64_t at) {
        builder.name(std::format("brainfuck_{}", at));
        builder.assume(pc_, at);
    }

    void translate(jit::BuilderRef builder, const Command &command, std::uint64_t at) {
        jit::Value pointer = builder.get(pointer_);

        switch (command.kind) {
        case Kind::Move: {
            jit::Value one = builder.iconst(jit::Type::I32, 1);
            jit::Value moved = builder.binary(command.opcode, pointer, one);
            jit::Value mask = builder.iconst(jit::Type::I32, TAPE_SIZE - 1);
            builder.set(pointer_, builder.band(moved, mask));
            break;
        }
        case Kind::Add: {
            jit::Value cell = builder.load(jit::Type::I32, 1, pointer);
            jit::Value one = builder.iconst(jit::Type::I32, 1);
            builder.store(1, pointer, builder.binary(command.opcode, cell, one));
            break;
        }
        case Kind::Output: {
            builder.set(pc_, builder.iconst(jit::Type::I64, at));
            builder.call(write_byte_, builder.load(jit::Type::I32, 1, pointer));
            break;
        }
        case Kind::Input: {
            builder.set(pc_, builder.iconst(jit::Type::I64, at));
            builder.store(1, pointer, builder.call(read_byte_));
            break;
        }
        case Kind::Loop: {
            jit::Value cell = builder.load(jit::Type::I32, 1, pointer);
            jit::Value zero = builder.iconst(jit::Type::I32, 0);
            jit::Value taken = builder.icmp(command.condition, cell, zero);
            builder.comment(taken, "Whether the loop branch is taken");
            std::uint64_t fallthrough = at + 1;

            if (command.target >= end_) {
                builder.set(pc_, builder.iconst(jit::Type::I64, command.target));
                builder.exit_if(taken);
                finish_block(builder, fallthrough);
            } else if (fallthrough >= end_) {
                builder.jump_if(taken, command.target);
                exit_at(builder, fallthrough);
            } else {
                builder.branch(taken, command.target, fallthrough);
            }

            break;
        }
        }
    }

    void finish_block(jit::BuilderRef builder, std::uint64_t next) {
        if (next >= end_) {
            exit_at(builder, next);
        } else {
            builder.jump(next);
        }
    }

    void write_location(Context &state, std::uint64_t at) const { state.pc = at; }

private:
    void exit_at(jit::BuilderRef builder, std::uint64_t at) const {
        builder.set(pc_, builder.iconst(jit::Type::I64, at));
        builder.exit();
    }

    std::vector<std::uint64_t> targets_;
    std::uint64_t end_;
    jit::Slot pointer_;
    jit::Slot pc_;
    jit::HostFunctionId write_byte_ = 0;
    jit::HostFunctionId read_byte_ = 0;
};

static std::string read_program(int argc, char **argv) {
    std::string source(DEFAULT_PROGRAM);

    if (argc == 2) {
        std::ifstream stream(argv[1], std::ios::binary);
        source.assign(std::istreambuf_iterator<char>(stream), {});
    }

    std::string program;

    for (char command : source) {
        if (std::string_view("><+-.,[]").contains(command)) {
            program.push_back(command);
        }
    }

    return program;
}

static std::optional<std::vector<std::uint64_t>> match_brackets(std::string_view program) {
    std::vector<std::uint64_t> targets(program.size());
    std::vector<std::uint64_t> open;

    for (std::uint64_t address = 0; address < program.size(); address++) {
        if (program[address] == '[') {
            open.push_back(address);
        } else if (program[address] == ']') {
            if (open.empty()) {
                std::println(stderr, "unmatched ']' at command {}", address);
                return std::nullopt;
            }

            std::uint64_t start = open.back();
            open.pop_back();
            targets[start] = address + 1;
            targets[address] = start + 1;
        }
    }

    if (!open.empty()) {
        std::println(stderr, "unmatched '[' at command {}", open.back());
        return std::nullopt;
    }

    return targets;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif

    if (argc > 2) {
        std::println(stderr, "usage: brainfuck [source.bf]");
        return 1;
    }

    std::string program = read_program(argc, argv);
    auto targets = match_brackets(program);

    if (!targets) {
        return 1;
    }

    jit::Guest guest;
    Brainfuck frontend(std::move(*targets), guest);

    std::vector<std::uint8_t> tape(TAPE_SIZE + 8);
    jit::DataMemory memory = jit::DataMemory::direct(tape);

    jit::Config config = jit::Config::defaults();
    config.access = jit::MemoryAccess::Direct;
    config.pinned = jit::SlotSet::of({frontend.pointer()});

    std::uint64_t end = frontend.end();
    auto engine = jit::Jit<Brainfuck>::create(guest, std::move(frontend), config, &memory);

    if (!engine) {
        std::println(stderr, "cannot create the JIT: {}", engine.error().message);
        return 1;
    }

    auto code = jit::CodeSource::from_bytes({reinterpret_cast<const std::uint8_t *>(program.data()), program.size()});
    Context state{};
    auto started = Clock::now();

    if (end != 0) {
        if (auto ran = engine->run(code, 0, state); !ran) {
            std::println(stderr, "cannot run the program: {}", ran.error().message);
            return 1;
        }
    }

    Milliseconds elapsed = Clock::now() - started;
    std::fflush(stdout);

    std::println(stderr, "Compiled {} ops into {} blocks.", program.size(), engine->block_count());
    std::println(stderr, "Run time: {:.6f}ms", elapsed.count());
}
