#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "jitastic/ffi.hpp"

namespace jitastic {

using ffi::Callbacks;
using ffi::CodeSource;
using ffi::Condition;
using ffi::Config;
using ffi::DataMemory;
using ffi::Effects;
using ffi::Endian;
using ffi::FlagCondition;
using ffi::FloatCondition;
using ffi::HostFunctionId;
using ffi::MemoryAccess;
using ffi::Opcode;
using ffi::Optimizations;
using ffi::Slot;
using ffi::SlotSet;
using ffi::Status;
using ffi::Type;
using ffi::Value;
using ffi::ValuePair;

struct Error {
    Status status;
    std::string message;
};

template <class T>
using Result = std::expected<T, Error>;

namespace detail {

inline Result<void> check(Status status) {
    if (status == Status::Ok) {
        return {};
    }

    return std::unexpected(Error{status, ffi::jit_last_error()});
}

inline std::string take(char *text) {
    std::string result = text;
    ffi::jit_string_free(text);
    return result;
}

template <auto Free>
struct Deleter {
    template <class T>
    void operator()(T *pointer) const noexcept {
        Free(pointer);
    }
};

template <class T>
struct HostType;

template <>
struct HostType<void> : std::integral_constant<Type, Type::Void> {};
template <>
struct HostType<bool> : std::integral_constant<Type, Type::Bool> {};
template <>
struct HostType<std::uint8_t> : std::integral_constant<Type, Type::I8> {};
template <>
struct HostType<std::int8_t> : std::integral_constant<Type, Type::I8> {};
template <>
struct HostType<std::uint16_t> : std::integral_constant<Type, Type::I16> {};
template <>
struct HostType<std::int16_t> : std::integral_constant<Type, Type::I16> {};
template <>
struct HostType<std::uint32_t> : std::integral_constant<Type, Type::I32> {};
template <>
struct HostType<std::int32_t> : std::integral_constant<Type, Type::I32> {};
template <>
struct HostType<std::uint64_t> : std::integral_constant<Type, Type::I64> {};
template <>
struct HostType<std::int64_t> : std::integral_constant<Type, Type::I64> {};
template <>
struct HostType<float> : std::integral_constant<Type, Type::F32> {};
template <>
struct HostType<double> : std::integral_constant<Type, Type::F64> {};

}

inline ffi::Value ffi::Value::none() noexcept { return jit_value_none(); }
inline bool ffi::Value::is_none() const noexcept { return jit_value_is_none(*this); }

inline ffi::SlotSet ffi::SlotSet::empty() noexcept { return jit_slot_set_empty(); }
inline ffi::SlotSet ffi::SlotSet::all() noexcept { return jit_slot_set_all(); }
inline void ffi::SlotSet::insert(Slot slot) noexcept { jit_slot_set_insert(this, slot); }

inline ffi::SlotSet ffi::SlotSet::of(std::initializer_list<Slot> slots) noexcept {
    SlotSet set = empty();

    for (Slot slot : slots) {
        set.insert(slot);
    }

    return set;
}

inline ffi::Effects ffi::Effects::none() noexcept { return jit_effects_none(); }
inline ffi::Effects ffi::Effects::all() noexcept { return jit_effects_all(); }

inline ffi::Optimizations ffi::Optimizations::defaults() noexcept { return jit_optimizations_default(); }
inline ffi::Optimizations ffi::Optimizations::none() noexcept { return Optimizations_NONE; }

inline ffi::Config ffi::Config::defaults() noexcept { return jit_config_default(); }

inline ffi::DataMemory ffi::DataMemory::direct(std::span<std::uint8_t> memory) noexcept {
    return jit_memory_direct(memory.data(), memory.size());
}

inline ffi::DataMemory ffi::DataMemory::from_callbacks(Callbacks callbacks) noexcept {
    return jit_memory_callbacks(callbacks);
}

inline ffi::CodeSource ffi::CodeSource::from_bytes(std::span<const std::uint8_t> bytes, std::uint64_t base) noexcept {
    return CodeSource{base, bytes.data(), bytes.size(), nullptr, nullptr, nullptr};
}

class Guest {
public:
    Guest() : handle_(ffi::jit_guest_new()) {}

    Slot slot(std::string_view name, Type type, std::size_t offset) {
        return ffi::jit_guest_add_slot(handle_.get(), std::string(name).c_str(), type, offset);
    }

    Slot narrow_slot(std::string_view name, Type type, std::uint32_t size, std::size_t offset) {
        auto name_text = std::string(name);
        return ffi::jit_guest_add_narrow_slot(handle_.get(), name_text.c_str(), type, size, offset);
    }

    template <class State, class R, class... Args>
    HostFunctionId host(std::string_view name, R (*function)(State &, Args...) noexcept,
                        Effects effects = Effects::all()) {
        constexpr std::array<Type, sizeof...(Args)> parameters{detail::HostType<Args>::value...};
        auto name_text = std::string(name);
        auto address = reinterpret_cast<ffi::HostFn>(function);

        return ffi::jit_guest_add_host(handle_.get(), name_text.c_str(), address, parameters.data(),
                                       sizeof...(Args), detail::HostType<R>::value, effects);
    }

    void memory(Endian endian, std::uint8_t address_bits) noexcept {
        ffi::jit_guest_set_memory(handle_.get(), endian, address_bits);
    }

    std::string display() const { return detail::take(ffi::jit_guest_display(handle_.get())); }

    ffi::Guest *raw() const noexcept { return handle_.get(); }

private:
    std::unique_ptr<ffi::Guest, detail::Deleter<ffi::jit_guest_free>> handle_;
};

class BuilderRef {
public:
    explicit BuilderRef(ffi::Builder *raw) noexcept : raw_(raw) {}

    ffi::Builder *raw() const noexcept { return raw_; }

    void name(std::string_view name) const { ffi::jit_set_name(raw_, std::string(name).c_str()); }
    void comment(std::string_view text) const { ffi::jit_set_comment(raw_, std::string(text).c_str()); }
    void comment(Value value, std::string_view text) const {
        ffi::jit_comment(raw_, value, std::string(text).c_str());
    }

    bool terminated() const noexcept { return ffi::jit_is_terminated(raw_); }

    std::optional<std::uint64_t> constant(Value value) const noexcept {
        std::uint64_t result;

        if (!ffi::jit_const_value(raw_, value, &result)) {
            return std::nullopt;
        }

        return result;
    }

    std::string display(const Guest &guest) const {
        return detail::take(ffi::jit_builder_display(raw_, guest.raw()));
    }

    Value iconst(Type type, std::uint64_t value) const noexcept { return ffi::jit_iconst(raw_, type, value); }
    Value bconst(bool value) const noexcept { return ffi::jit_bconst(raw_, value); }
    Value get(Slot slot) const noexcept { return ffi::jit_get_state(raw_, slot); }
    void set(Slot slot, Value value) const noexcept { ffi::jit_set_state(raw_, slot, value); }
    void assume(Slot slot, std::uint64_t value) const noexcept { ffi::jit_assume(raw_, slot, value); }
    void transient(SlotSet slots) const noexcept { ffi::jit_set_transient(raw_, slots); }
    void synchronize() const noexcept { ffi::jit_synchronize_state(raw_); }
    void flush(SlotSet slots) const noexcept { ffi::jit_flush(raw_, slots); }

    Value binary(Opcode opcode, Value a, Value b) const noexcept { return ffi::jit_binary(raw_, opcode, a, b); }
    ValuePair binary_flags(Opcode opcode, Value a, Value b) const noexcept {
        return ffi::jit_binary_flags(raw_, opcode, a, b);
    }
    Value ternary(Opcode opcode, Value a, Value b, Value carry) const noexcept {
        return ffi::jit_ternary(raw_, opcode, a, b, carry);
    }
    ValuePair ternary_flags(Opcode opcode, Value a, Value b, Value carry) const noexcept {
        return ffi::jit_ternary_flags(raw_, opcode, a, b, carry);
    }

    Value iadd(Value a, Value b) const noexcept { return ffi::jit_iadd(raw_, a, b); }
    Value isub(Value a, Value b) const noexcept { return ffi::jit_isub(raw_, a, b); }
    Value imul(Value a, Value b) const noexcept { return ffi::jit_imul(raw_, a, b); }
    Value iadc(Value a, Value b, Value carry) const noexcept { return ffi::jit_iadc(raw_, a, b, carry); }
    Value isbc(Value a, Value b, Value carry) const noexcept { return ffi::jit_isbc(raw_, a, b, carry); }
    Value band(Value a, Value b) const noexcept { return ffi::jit_band(raw_, a, b); }
    Value bor(Value a, Value b) const noexcept { return ffi::jit_bor(raw_, a, b); }
    Value bxor(Value a, Value b) const noexcept { return ffi::jit_bxor(raw_, a, b); }
    Value shl(Value a, Value b) const noexcept { return ffi::jit_shl(raw_, a, b); }
    Value lshr(Value a, Value b) const noexcept { return ffi::jit_lshr(raw_, a, b); }
    Value ashr(Value a, Value b) const noexcept { return ffi::jit_ashr(raw_, a, b); }
    Value rotr(Value a, Value b) const noexcept { return ffi::jit_rotr(raw_, a, b); }
    Value bnot(Value a) const noexcept { return ffi::jit_bnot(raw_, a); }
    Value bswap(Value value, std::uint32_t size) const noexcept { return ffi::jit_bswap(raw_, value, size); }
    Value zext(Type type, Value a) const noexcept { return ffi::jit_zext(raw_, type, a); }
    Value sext(Type type, Value a) const noexcept { return ffi::jit_sext(raw_, type, a); }
    Value trunc(Type type, Value a) const noexcept { return ffi::jit_trunc(raw_, type, a); }
    Value clz(Value a) const noexcept { return ffi::jit_clz(raw_, a); }
    Value icmp(Condition condition, Value a, Value b) const noexcept {
        return ffi::jit_icmp(raw_, condition, a, b);
    }
    Value test_flags(Value flags, FlagCondition condition) const noexcept {
        return ffi::jit_test_flags(raw_, flags, condition);
    }
    Value select(Value condition, Value a, Value b) const noexcept {
        return ffi::jit_select(raw_, condition, a, b);
    }

    Value fcmp(FloatCondition condition, Value a, Value b) const noexcept {
        return ffi::jit_fcmp(raw_, condition, a, b);
    }
    Value float_unary(Opcode opcode, Type type, Value source) const noexcept {
        return ffi::jit_float_unary(raw_, opcode, type, source);
    }
    Value float_binary(Opcode opcode, Value a, Value b) const noexcept {
        return ffi::jit_float_binary(raw_, opcode, a, b);
    }
    Value multiply_add(Opcode opcode, Value a, Value b, Value addend) const noexcept {
        return ffi::jit_multiply_add(raw_, opcode, a, b, addend);
    }
    Value shuffle(Value a, Value b, std::uint8_t selector) const noexcept {
        return ffi::jit_shuffle(raw_, a, b, selector);
    }
    Value extract_lane(Value vector, std::uint32_t lane) const noexcept {
        return ffi::jit_extract_lane(raw_, vector, lane);
    }

    Value sign_extend_inreg(Value value, std::uint32_t bits) const noexcept {
        return ffi::jit_sign_extend_inreg(raw_, value, bits);
    }
    Value align_down(Value value, std::uint64_t alignment) const noexcept {
        return ffi::jit_align_down(raw_, value, alignment);
    }
    Value logical_not(Value predicate) const noexcept { return ffi::jit_not(raw_, predicate); }
    Value test_bits(Value value, std::uint64_t mask) const noexcept { return ffi::jit_test_bits(raw_, value, mask); }
    Value insert_bits(Value base, Value positioned, std::uint64_t mask) const noexcept {
        return ffi::jit_insert_bits(raw_, base, positioned, mask);
    }
    void define_bit_predicate(Value value, std::uint32_t bit, Value predicate) const noexcept {
        ffi::jit_define_bit_predicate(raw_, value, bit, predicate);
    }

    Value load(Type type, std::uint32_t size, Value address) const noexcept {
        return ffi::jit_load(raw_, type, size, address);
    }
    void store(std::uint32_t size, Value address, Value value) const noexcept {
        ffi::jit_store(raw_, size, address, value);
    }
    Value load_host(Type type, std::uint32_t size, Value address) const noexcept {
        return ffi::jit_load_host(raw_, type, size, address);
    }
    void store_host(std::uint32_t size, Value address, Value value) const noexcept {
        ffi::jit_store_host(raw_, size, address, value);
    }
    Value state_address() const noexcept { return ffi::jit_state_address(raw_); }

    template <std::same_as<Value>... Args>
    Value call(HostFunctionId function, Args... arguments) const noexcept {
        const std::array<Value, sizeof...(Args)> values{arguments...};
        return ffi::jit_call(raw_, function, values.data(), sizeof...(Args));
    }

    template <std::same_as<Value>... Args>
    Value call_if(Value condition, HostFunctionId function, Args... arguments) const noexcept {
        const std::array<Value, sizeof...(Args)> values{arguments...};
        return ffi::jit_call_if(raw_, condition, function, values.data(), sizeof...(Args));
    }

    void exit() const noexcept { ffi::jit_exit(raw_); }
    void exit_if(Value condition) const noexcept { ffi::jit_exit_if(raw_, condition); }
    void jump(std::uint64_t target) const noexcept { ffi::jit_jump(raw_, target); }
    void jump_if(Value condition, std::uint64_t target) const noexcept { ffi::jit_jump_if(raw_, condition, target); }
    void branch(Value condition, std::uint64_t taken, std::uint64_t fallthrough) const noexcept {
        ffi::jit_branch(raw_, condition, taken, fallthrough);
    }
    void jump_indirect(Value target) const noexcept { ffi::jit_jump_indirect(raw_, target); }
    void jump_return(Value target) const noexcept { ffi::jit_jump_return(raw_, target); }
    void push_return(std::uint64_t target) const noexcept { ffi::jit_push_return(raw_, target); }

protected:
    ffi::Builder *raw_;
};

class FunctionBuilder : public BuilderRef {
public:
    explicit FunctionBuilder(const Guest &guest, Optimizations optimizations = Optimizations::defaults())
        : BuilderRef(ffi::jit_builder_new(guest.raw(), &optimizations)) {}

    FunctionBuilder(FunctionBuilder &&other) noexcept : BuilderRef(std::exchange(other.raw_, nullptr)) {}

    FunctionBuilder &operator=(FunctionBuilder &&other) noexcept {
        std::swap(raw_, other.raw_);
        return *this;
    }

    ~FunctionBuilder() { ffi::jit_builder_free(raw_); }

    void reset() const noexcept { ffi::jit_builder_reset(raw_); }
};

template <class State>
class Block {
public:
    explicit Block(ffi::Block *raw) noexcept : handle_(raw) {}

    void operator()(State &state, const DataMemory *memory = nullptr) const noexcept {
        ffi::jit_block_run(handle_.get(), &state, memory);
    }

    std::span<const std::uint8_t> code() const noexcept {
        std::size_t length;
        const std::uint8_t *code = ffi::jit_block_code(handle_.get(), &length);
        return {code, length};
    }

    ffi::Block *raw() const noexcept { return handle_.get(); }

private:
    std::unique_ptr<ffi::Block, detail::Deleter<ffi::jit_block_free>> handle_;
};

template <class State>
class Compiler {
public:
    static Result<Compiler> create(const Guest &guest, const Config &config = Config::defaults()) {
        ffi::Compiler *raw = nullptr;
        auto created = detail::check(ffi::jit_compiler_new(guest.raw(), &config, sizeof(State), &raw));

        return created.transform([&] { return Compiler(raw); });
    }

    Result<Block<State>> compile(const BuilderRef &builder, const DataMemory *memory = nullptr) {
        ffi::Block *raw = nullptr;
        auto compiled = detail::check(ffi::jit_compile(handle_.get(), builder.raw(), memory, &raw));

        return compiled.transform([&] { return Block<State>(raw); });
    }

private:
    explicit Compiler(ffi::Compiler *raw) noexcept : handle_(raw) {}

    std::unique_ptr<ffi::Compiler, detail::Deleter<ffi::jit_compiler_free>> handle_;
};

class Code {
public:
    explicit Code(const ffi::Code *raw) noexcept : raw_(raw) {}

    bool read(std::uint64_t address, std::span<std::uint8_t> buffer) const noexcept {
        return ffi::jit_code_read(raw_, address, buffer.data(), buffer.size());
    }

    template <class T>
        requires std::is_trivially_copyable_v<T>
    std::optional<T> read(std::uint64_t address) const noexcept {
        std::array<std::uint8_t, sizeof(T)> bytes;

        if (!read(address, bytes)) {
            return std::nullopt;
        }

        T value;
        std::memcpy(&value, bytes.data(), sizeof(T));
        return value;
    }

private:
    const ffi::Code *raw_;
};

template <class F>
concept Frontend = requires(F &frontend, const F &view, BuilderRef builder, Code code, std::uint64_t at,
                            const typename F::Decoded &decoded) {
    typename F::State;
    typename F::Decoded;
    { view.decode(code, at) } -> std::same_as<std::optional<typename F::Decoded>>;
    { view.next(at, decoded) } -> std::same_as<std::optional<std::uint64_t>>;
    { view.ends_block(decoded) } -> std::same_as<bool>;
    frontend.translate(builder, decoded, at);
    frontend.finish_block(builder, at);
} && std::is_trivially_copyable_v<typename F::Decoded> && sizeof(typename F::Decoded) <= sizeof(ffi::Instruction);

template <Frontend F>
class Jit {
public:
    using State = typename F::State;
    using Decoded = typename F::Decoded;

    static Result<Jit> create(const Guest &guest, F frontend, const Config &config = Config::defaults(),
                              const DataMemory *memory = nullptr) {
        auto owned = std::make_unique<F>(std::move(frontend));
        ffi::Frontend vtable = callbacks(owned.get());
        ffi::Engine *raw = nullptr;
        auto created =
            detail::check(ffi::jit_engine_new(guest.raw(), &vtable, &config, memory, sizeof(State), &raw));

        return created.transform([&] { return Jit(std::move(owned), raw); });
    }

    Result<void> run(const CodeSource &code, std::uint64_t at, State &state) {
        return detail::check(ffi::jit_run(handle_.get(), &code, at, &state));
    }

    Result<void> precompile(const CodeSource &code, std::uint64_t at) {
        return detail::check(ffi::jit_precompile(handle_.get(), &code, at, nullptr));
    }

    Result<void> invalidate(std::uint64_t at) {
        return detail::check(ffi::jit_invalidate(handle_.get(), at, nullptr));
    }

    Result<void> clear() { return detail::check(ffi::jit_engine_clear(handle_.get())); }

    std::size_t block_count() const noexcept { return ffi::jit_engine_block_count(handle_.get()); }

    std::span<const std::uint8_t> code(std::uint64_t at) const noexcept {
        std::size_t length = 0;
        const std::uint8_t *code = ffi::jit_engine_code(handle_.get(), at, &length);
        return {code, length};
    }

    F &frontend() noexcept { return *frontend_; }
    const F &frontend() const noexcept { return *frontend_; }

private:
    Jit(std::unique_ptr<F> frontend, ffi::Engine *raw) noexcept : frontend_(std::move(frontend)), handle_(raw) {}

    static Decoded load(const ffi::Instruction *instruction) noexcept {
        Decoded decoded;
        std::memcpy(&decoded, instruction, sizeof(Decoded));
        return decoded;
    }

    static ffi::Frontend callbacks(F *frontend) noexcept {
        ffi::Frontend vtable{};
        vtable.user = frontend;

        vtable.decode = [](void *user, const ffi::Code *code, std::uint64_t at,
                           ffi::Instruction *instruction) noexcept {
            auto decoded = static_cast<const F *>(user)->decode(Code(code), at);

            if (!decoded) {
                return false;
            }

            std::memcpy(instruction, &*decoded, sizeof(Decoded));
            return true;
        };

        vtable.next = [](void *user, std::uint64_t at, const ffi::Instruction *instruction,
                         std::uint64_t *next) noexcept {
            auto found = static_cast<const F *>(user)->next(at, load(instruction));

            if (!found) {
                return false;
            }

            *next = *found;
            return true;
        };

        vtable.ends_block = [](void *user, const ffi::Instruction *instruction) noexcept {
            return static_cast<const F *>(user)->ends_block(load(instruction));
        };

        vtable.translate = [](void *user, ffi::Builder *builder, const ffi::Instruction *instruction,
                              std::uint64_t at) noexcept {
            static_cast<F *>(user)->translate(BuilderRef(builder), load(instruction), at);
        };

        vtable.finish_block = [](void *user, ffi::Builder *builder, std::uint64_t next) noexcept {
            static_cast<F *>(user)->finish_block(BuilderRef(builder), next);
        };

        if constexpr (requires(F &f, BuilderRef b, std::uint64_t at) { f.begin_block(b, at); }) {
            vtable.begin_block = [](void *user, ffi::Builder *builder, std::uint64_t at) noexcept {
                static_cast<F *>(user)->begin_block(BuilderRef(builder), at);
            };
        }

        if constexpr (requires(const F &f, State &state, std::uint64_t at) { f.write_location(state, at); }) {
            vtable.write_location = [](void *user, void *state, std::uint64_t at) noexcept {
                static_cast<const F *>(user)->write_location(*static_cast<State *>(state), at);
            };
        }

        return vtable;
    }

    std::unique_ptr<F> frontend_;
    std::unique_ptr<ffi::Engine, detail::Deleter<ffi::jit_engine_free>> handle_;
};

}
