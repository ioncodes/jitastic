#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>

namespace jitastic {
namespace ffi {

enum class Type : uint8_t {
  Void,
  Bool,
  I8,
  I16,
  I32,
  I64,
  F8,
  F16,
  F32,
  F64,
  F32X4,
  Flags,
};

enum class Opcode : uint16_t {
  Iconst,
  Bitcast,
  Fconvert,
  Fsqrt,
  FfromSint,
  FtoSintSat,
  Fadd,
  Fsub,
  Fmul,
  Fdiv,
  Fmin,
  Fmax,
  Fcmp,
  Fma,
  Fms,
  GetState,
  SetState,
  SetStateIf,
  Iadd,
  Isub,
  Imul,
  Udiv,
  Sdiv,
  Band,
  Bor,
  Bxor,
  Shl,
  Lshr,
  Ashr,
  Rotr,
  Bnot,
  Bswap,
  Zext,
  Sext,
  SextInReg,
  Trunc,
  Clz,
  Icmp,
  Select,
  Load,
  LoadHost,
  Store,
  StoreHost,
  Call,
  CallIf,
  ExitIf,
  Exit,
  JumpIf,
  Jump,
  JumpIndirect,
  JumpReturn,
  PushReturn,
  Iadc,
  Isbc,
  TestFlags,
  StateAddress,
  Shuffle,
  ExtractLane,
};

enum class FloatCondition : uint32_t {
  Eq,
  Ne,
  Lt,
  Le,
  Gt,
  Ge,
  Ordered,
  Unordered,
};

enum class Condition : uint32_t {
  Eq,
  Ne,
  Ult,
  Ule,
  Ugt,
  Uge,
  Slt,
  Sle,
  Sgt,
  Sge,
};

enum class FlagCondition : uint32_t {
  Zero,
  NotZero,
  Carry,
  NotCarry,
  Negative,
  NotNegative,
  Overflow,
  NotOverflow,
  Less,
  GreaterEqual,
  LessEqual,
  Greater,
};

enum class Status {
  Ok,
  Arena,
  Patch,
  CacheUnavailable,
  Layout,
  AddressSpace,
  Pin,
  Memory,
  Translate,
  Lower,
  Allocate,
  Assemble,
  Fault,
};

enum class MemoryAccess : uint32_t {
  Callbacks,
  Direct,
  Fastmem,
};

enum class Endian : uint32_t {
  Little,
  Big,
};

struct Block;

struct Compiler;

struct Engine;

struct Guest;

struct Code;

struct Dependencies;

struct Builder;

struct Optimizations {
  bool fold_flags;
  bool packed_bits;
  bool common_subexpressions;
  bool known_location;
  bool reassociate;
  bool fold_mask;
  bool dead_code;
  bool fuse_branch;
  bool forward_stores;
  bool conditional_jump_stores;
  static Optimizations defaults() noexcept;
  static Optimizations none() noexcept;
};
constexpr static const Optimizations Optimizations_NONE = Optimizations{
  /* .fold_flags = */ false,
  /* .packed_bits = */ false,
  /* .common_subexpressions = */ false,
  /* .known_location = */ false,
  /* .reassociate = */ false,
  /* .fold_mask = */ false,
  /* .dead_code = */ false,
  /* .fuse_branch = */ false,
  /* .forward_stores = */ false,
  /* .conditional_jump_stores = */ false
};
constexpr static const Optimizations Optimizations_INLINE = Optimizations{
  /* .fold_flags = */ true,
  /* .packed_bits = */ true,
  /* .common_subexpressions = */ true,
  /* .known_location = */ true,
  /* .reassociate = */ true,
  /* .fold_mask = */ true,
  /* .dead_code = */ true,
  /* .fuse_branch = */ true,
  /* .forward_stores = */ true,
  /* .conditional_jump_stores = */ false
};

using InstructionId = uint32_t;

struct Value {
  enum class Tag : uint32_t {
    Result,
    Flags,
  };

  struct Result_Body {
    InstructionId _0;
  };

  struct Flags_Body {
    InstructionId _0;
  };

  Tag tag;
  union {
    Result_Body result;
    Flags_Body flags;
  };
  static Value none() noexcept;
  bool is_none() const noexcept;
};

using Slot = uint16_t;

struct SlotSet {
  uint64_t _0[4];
  static SlotSet empty() noexcept;
  static SlotSet all() noexcept;
  static SlotSet of(std::initializer_list<Slot> slots) noexcept;
  void insert(Slot slot) noexcept;
};


struct ValuePair {
  Value result;
  Value flags;
};

using HostFunctionId = uint32_t;

struct Effects {
  SlotSet reads;
  SlotSet writes;
  bool may_exit;
  static Effects none() noexcept;
  static Effects all() noexcept;
};

struct Config {
  MemoryAccess access;
  uint32_t dispatch_shift;
  uint32_t fault_patch_threshold;
  bool linking;
  size_t arena_capacity;
  size_t max_block_instructions;
  Effects memory_effects;
  SlotSet pinned;
  Optimizations optimizations;
  static Config defaults() noexcept;
};

struct Callbacks {
  uint8_t *user_context;
  uint64_t (*read)(uint8_t*, uint64_t, uint32_t);
  void (*write)(uint8_t*, uint64_t, uint32_t, uint64_t);
};

struct DataMemory {
  MemoryAccess kind;
  uint32_t page_shift;
  uint8_t *base;
  size_t size;
  Callbacks callbacks;
  const size_t *page_table;
  static DataMemory direct(std::span<uint8_t> memory) noexcept;
  static DataMemory from_callbacks(Callbacks callbacks) noexcept;
};

struct FaultResult {
  enum class Tag : uint32_t {
    Handled,
    Redirect,
    NotOurs,
  };

  struct FaultRedirect {
    const uint8_t *target;
    const uint8_t *return_address;
  };

  Tag tag;
  union {
    FaultRedirect redirect;
  };
};

struct Instruction {
  uint64_t words[4];
};

using DecodeFn = bool(*)(void*, const Code*, uint64_t, Instruction*);

using NextFn = bool(*)(void*, uint64_t, const Instruction*, uint64_t*);

using EndsBlockFn = bool(*)(void*, const Instruction*);

using TranslateFn = void(*)(void*, Builder*, const Instruction*, uint64_t);

using FinishBlockFn = void(*)(void*, Builder*, uint64_t);

struct Frontend {
  void *user;
  DecodeFn decode;
  NextFn next;
  EndsBlockFn ends_block;
  TranslateFn translate;
  FinishBlockFn finish_block;
  void (*begin_block)(void*, Builder*, uint64_t);
  void (*write_location)(void*, void*, uint64_t);
  void (*destroy)(void*);
};

struct CodeSource {
  uint64_t base;
  const uint8_t *bytes;
  size_t length;
  void *user;
  bool (*read)(void*, uint64_t, uint8_t*, size_t);
  void (*code_dependencies)(void*, uint64_t, size_t, Dependencies*);
  static CodeSource from_bytes(std::span<const uint8_t> bytes, uint64_t base = 0) noexcept;
};

using CodeDependency = uint64_t;

struct FaultStatistics {
  uint64_t redirected;
  uint64_t patched_calls;
  uint64_t stubs;
  uint64_t stub_calls;
};

struct Listing {
  char *gir;
  char *mir;
  uint8_t *code;
  size_t code_length;
};

using HostFn = void(*)();

extern "C" {

Builder *jit_builder_new(const Guest *guest, const Optimizations *optimizations);

void jit_builder_free(Builder *builder);

void jit_builder_reset(Builder *builder);

char *jit_builder_display(const Builder *builder, const Guest *guest);

bool jit_is_terminated(const Builder *builder);

bool jit_const_value(const Builder *builder, Value value, uint64_t *out);

void jit_set_name(Builder *builder, const char *name);

void jit_set_comment(Builder *builder, const char *comment);

void jit_comment(Builder *builder, Value value, const char *comment);

Value jit_iconst(Builder *builder, Type ty, uint64_t value);

Value jit_bconst(Builder *builder, bool value);

Value jit_get_state(Builder *builder, Slot slot);

void jit_set_state(Builder *builder, Slot slot, Value value);

void jit_assume(Builder *builder, Slot slot, uint64_t value);

void jit_set_transient(Builder *builder, SlotSet slots);

void jit_synchronize_state(Builder *builder);

void jit_flush(Builder *builder, SlotSet slots);

Value jit_bswap(Builder *builder, Value value, uint32_t size);

Value jit_binary(Builder *builder, Opcode opcode, Value a, Value b);

ValuePair jit_binary_flags(Builder *builder, Opcode opcode, Value a, Value b);

Value jit_ternary(Builder *builder, Opcode opcode, Value a, Value b, Value carry);

ValuePair jit_ternary_flags(Builder *builder, Opcode opcode, Value a, Value b, Value carry);

Value jit_fcmp(Builder *builder, FloatCondition condition, Value a, Value b);

Value jit_multiply_add(Builder *builder, Opcode opcode, Value a, Value b, Value addend);

Value jit_float_unary(Builder *builder, Opcode opcode, Type ty, Value source);

Value jit_float_binary(Builder *builder, Opcode opcode, Value a, Value b);

Value jit_shuffle(Builder *builder, Value a, Value b, uint8_t selector);

Value jit_extract_lane(Builder *builder, Value vector, uint32_t lane);

Value jit_iadd(Builder *builder, Value a, Value b);

Value jit_isub(Builder *builder, Value a, Value b);

Value jit_imul(Builder *builder, Value a, Value b);

Value jit_iadc(Builder *builder, Value a, Value b, Value carry);

Value jit_isbc(Builder *builder, Value a, Value b, Value carry);

Value jit_band(Builder *builder, Value a, Value b);

Value jit_bor(Builder *builder, Value a, Value b);

Value jit_bxor(Builder *builder, Value a, Value b);

Value jit_shl(Builder *builder, Value a, Value b);

Value jit_lshr(Builder *builder, Value a, Value b);

Value jit_ashr(Builder *builder, Value a, Value b);

Value jit_rotr(Builder *builder, Value a, Value b);

Value jit_bnot(Builder *builder, Value a);

Value jit_zext(Builder *builder, Type ty, Value a);

Value jit_sext(Builder *builder, Type ty, Value a);

Value jit_trunc(Builder *builder, Type ty, Value a);

Value jit_clz(Builder *builder, Value a);

Value jit_icmp(Builder *builder, Condition condition, Value a, Value b);

Value jit_test_flags(Builder *builder, Value flags, FlagCondition condition);

Value jit_select(Builder *builder, Value condition, Value a, Value b);

Value jit_sign_extend_inreg(Builder *builder, Value value, uint32_t source_bits);

Value jit_align_down(Builder *builder, Value value, uint64_t alignment);

Value jit_not(Builder *builder, Value predicate);

Value jit_test_bits(Builder *builder, Value value, uint64_t mask);

Value jit_insert_bits(Builder *builder, Value base, Value positioned_value, uint64_t mask);

void jit_define_bit_predicate(Builder *builder, Value value, uint32_t bit, Value predicate);

Value jit_load(Builder *builder, Type ty, uint32_t size, Value address);

void jit_store(Builder *builder, uint32_t size, Value address, Value value);

Value jit_load_host(Builder *builder, Type ty, uint32_t size, Value address);

void jit_store_host(Builder *builder, uint32_t size, Value address, Value value);

Value jit_state_address(Builder *builder);

Value jit_call(Builder *builder,
               HostFunctionId function,
               const Value *arguments,
               size_t argument_count);

Value jit_call_if(Builder *builder,
                  Value condition,
                  HostFunctionId function,
                  const Value *arguments,
                  size_t argument_count);

void jit_exit(Builder *builder);

void jit_exit_if(Builder *builder, Value condition);

void jit_jump(Builder *builder, uint64_t target);

void jit_jump_if(Builder *builder, Value condition, uint64_t target);

void jit_branch(Builder *builder, Value condition, uint64_t taken, uint64_t fallthrough);

void jit_jump_indirect(Builder *builder, Value target);

void jit_jump_return(Builder *builder, Value target);

void jit_push_return(Builder *builder, uint64_t target);

Status jit_compiler_new(const Guest *guest,
                        const Config *config,
                        size_t state_size,
                        Compiler **out);

void jit_compiler_free(Compiler *compiler);

Status jit_compile(Compiler *compiler,
                   const Builder *builder,
                   const DataMemory *memory,
                   Block **out);

void jit_block_free(Block *block);

void jit_block_run(const Block *block, void *state, const DataMemory *memory);

const uint8_t *jit_block_code(const Block *block, size_t *length);

Status jit_block_handle_fault(const Block *block,
                              const uint8_t *instruction_address,
                              const uint8_t *fault_address,
                              FaultResult *out);

Status jit_engine_new(const Guest *guest,
                      const Frontend *frontend,
                      const Config *config,
                      const DataMemory *memory,
                      size_t state_size,
                      Engine **out);

void jit_engine_free(Engine *engine);

Status jit_run(Engine *engine, const CodeSource *code, uint64_t at, void *state);

Status jit_run_cached(Engine *engine, uint64_t at, void *state, bool *exited, uint64_t *next);

Status jit_precompile(Engine *engine, const CodeSource *code, uint64_t at, bool *compiled);

size_t jit_engine_block_count(const Engine *engine);

const uint8_t *jit_engine_code(const Engine *engine, uint64_t at, size_t *length);

Status jit_invalidate(Engine *engine, uint64_t at, size_t *removed);

Status jit_invalidate_dependency(Engine *engine, CodeDependency dependency, size_t *removed);

Status jit_engine_clear(Engine *engine);

Status jit_engine_handle_fault(const Engine *engine,
                               const uint8_t *instruction_address,
                               const uint8_t *fault_address,
                               FaultResult *out);

FaultStatistics jit_engine_fault_statistics(const Engine *engine);

Status jit_engine_listing(Engine *engine, const CodeSource *code, uint64_t at, Listing *out);

void jit_listing_free(Listing *listing);

const char *jit_last_error();

void jit_string_free(char *text);

Guest *jit_guest_new();

void jit_guest_free(Guest *guest);

Slot jit_guest_add_slot(Guest *guest, const char *name, Type ty, size_t offset);

Slot jit_guest_add_narrow_slot(Guest *guest,
                               const char *name,
                               Type ty,
                               uint32_t size,
                               size_t offset);

HostFunctionId jit_guest_add_host(Guest *guest,
                                  const char *name,
                                  HostFn function,
                                  const Type *parameters,
                                  size_t parameter_count,
                                  Type return_type,
                                  Effects effects);

void jit_guest_set_memory(Guest *guest, Endian endian, uint8_t address_bits);

char *jit_guest_display(const Guest *guest);

DataMemory jit_memory_callbacks(Callbacks callbacks);

DataMemory jit_memory_direct(uint8_t *base, size_t size);

DataMemory jit_memory_fastmem(uint8_t *base,
                              size_t size,
                              Callbacks callbacks,
                              const size_t *page_table,
                              uint32_t page_shift);

bool jit_code_read(const Code *code, uint64_t address, uint8_t *buffer, size_t length);

void jit_dependencies_push(Dependencies *dependencies, CodeDependency dependency);

Value jit_value_none();

bool jit_value_is_none(Value value);

SlotSet jit_slot_set_empty();

SlotSet jit_slot_set_all();

void jit_slot_set_insert(SlotSet *set, Slot slot);

Effects jit_effects_none();

Effects jit_effects_all();

Config jit_config_default();

Optimizations jit_optimizations_default();

Optimizations jit_optimizations_none();

}  // extern "C"

}  // namespace ffi
}  // namespace jitastic
