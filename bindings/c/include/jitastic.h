#ifndef JITASTIC_H
#define JITASTIC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum jit_type
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint8_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_TYPE_VOID,
  JIT_TYPE_BOOL,
  JIT_TYPE_I8,
  JIT_TYPE_I16,
  JIT_TYPE_I32,
  JIT_TYPE_I64,
  JIT_TYPE_F8,
  JIT_TYPE_F16,
  JIT_TYPE_F32,
  JIT_TYPE_F64,
  JIT_TYPE_F32X4,
  JIT_TYPE_FLAGS,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_type jit_type;
#else
typedef uint8_t jit_type;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

enum jit_opcode
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint16_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_OPCODE_ICONST,
  JIT_OPCODE_BITCAST,
  JIT_OPCODE_FCONVERT,
  JIT_OPCODE_FSQRT,
  JIT_OPCODE_FFROM_SINT,
  JIT_OPCODE_FTO_SINT_SAT,
  JIT_OPCODE_FADD,
  JIT_OPCODE_FSUB,
  JIT_OPCODE_FMUL,
  JIT_OPCODE_FDIV,
  JIT_OPCODE_FMIN,
  JIT_OPCODE_FMAX,
  JIT_OPCODE_FCMP,
  JIT_OPCODE_FMA,
  JIT_OPCODE_FMS,
  JIT_OPCODE_GET_STATE,
  JIT_OPCODE_SET_STATE,
  JIT_OPCODE_SET_STATE_IF,
  JIT_OPCODE_IADD,
  JIT_OPCODE_ISUB,
  JIT_OPCODE_IMUL,
  JIT_OPCODE_UDIV,
  JIT_OPCODE_SDIV,
  JIT_OPCODE_BAND,
  JIT_OPCODE_BOR,
  JIT_OPCODE_BXOR,
  JIT_OPCODE_SHL,
  JIT_OPCODE_LSHR,
  JIT_OPCODE_ASHR,
  JIT_OPCODE_ROTR,
  JIT_OPCODE_BNOT,
  JIT_OPCODE_BSWAP,
  JIT_OPCODE_ZEXT,
  JIT_OPCODE_SEXT,
  JIT_OPCODE_SEXT_IN_REG,
  JIT_OPCODE_TRUNC,
  JIT_OPCODE_CLZ,
  JIT_OPCODE_ICMP,
  JIT_OPCODE_SELECT,
  JIT_OPCODE_LOAD,
  JIT_OPCODE_LOAD_HOST,
  JIT_OPCODE_STORE,
  JIT_OPCODE_STORE_HOST,
  JIT_OPCODE_CALL,
  JIT_OPCODE_CALL_IF,
  JIT_OPCODE_EXIT_IF,
  JIT_OPCODE_EXIT,
  JIT_OPCODE_JUMP_IF,
  JIT_OPCODE_JUMP,
  JIT_OPCODE_JUMP_INDIRECT,
  JIT_OPCODE_JUMP_RETURN,
  JIT_OPCODE_PUSH_RETURN,
  JIT_OPCODE_IADC,
  JIT_OPCODE_ISBC,
  JIT_OPCODE_TEST_FLAGS,
  JIT_OPCODE_STATE_ADDRESS,
  JIT_OPCODE_SHUFFLE,
  JIT_OPCODE_EXTRACT_LANE,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_opcode jit_opcode;
#else
typedef uint16_t jit_opcode;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

enum jit_float_condition
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_FLOAT_CONDITION_EQ,
  JIT_FLOAT_CONDITION_NE,
  JIT_FLOAT_CONDITION_LT,
  JIT_FLOAT_CONDITION_LE,
  JIT_FLOAT_CONDITION_GT,
  JIT_FLOAT_CONDITION_GE,
  JIT_FLOAT_CONDITION_ORDERED,
  JIT_FLOAT_CONDITION_UNORDERED,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_float_condition jit_float_condition;
#else
typedef uint32_t jit_float_condition;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

enum jit_condition
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_CONDITION_EQ,
  JIT_CONDITION_NE,
  JIT_CONDITION_ULT,
  JIT_CONDITION_ULE,
  JIT_CONDITION_UGT,
  JIT_CONDITION_UGE,
  JIT_CONDITION_SLT,
  JIT_CONDITION_SLE,
  JIT_CONDITION_SGT,
  JIT_CONDITION_SGE,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_condition jit_condition;
#else
typedef uint32_t jit_condition;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

enum jit_flag_condition
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_FLAG_CONDITION_ZERO,
  JIT_FLAG_CONDITION_NOT_ZERO,
  JIT_FLAG_CONDITION_CARRY,
  JIT_FLAG_CONDITION_NOT_CARRY,
  JIT_FLAG_CONDITION_NEGATIVE,
  JIT_FLAG_CONDITION_NOT_NEGATIVE,
  JIT_FLAG_CONDITION_OVERFLOW,
  JIT_FLAG_CONDITION_NOT_OVERFLOW,
  JIT_FLAG_CONDITION_LESS,
  JIT_FLAG_CONDITION_GREATER_EQUAL,
  JIT_FLAG_CONDITION_LESS_EQUAL,
  JIT_FLAG_CONDITION_GREATER,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_flag_condition jit_flag_condition;
#else
typedef uint32_t jit_flag_condition;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

typedef enum jit_status {
  JIT_STATUS_OK,
  JIT_STATUS_ARENA,
  JIT_STATUS_PATCH,
  JIT_STATUS_CACHE_UNAVAILABLE,
  JIT_STATUS_LAYOUT,
  JIT_STATUS_ADDRESS_SPACE,
  JIT_STATUS_PIN,
  JIT_STATUS_MEMORY,
  JIT_STATUS_TRANSLATE,
  JIT_STATUS_LOWER,
  JIT_STATUS_ALLOCATE,
  JIT_STATUS_ASSEMBLE,
  JIT_STATUS_FAULT,
} jit_status;

enum jit_memory_access
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_MEMORY_ACCESS_CALLBACKS,
  JIT_MEMORY_ACCESS_DIRECT,
  JIT_MEMORY_ACCESS_FASTMEM,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_memory_access jit_memory_access;
#else
typedef uint32_t jit_memory_access;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

enum jit_endian
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_ENDIAN_LITTLE,
  JIT_ENDIAN_BIG,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_endian jit_endian;
#else
typedef uint32_t jit_endian;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

typedef struct jit_block jit_block;

typedef struct jit_compiler jit_compiler;

typedef struct jit_engine jit_engine;

typedef struct jit_guest jit_guest;

typedef struct jit_code jit_code;

typedef struct jit_dependencies jit_dependencies;

typedef struct jit_builder jit_builder;

typedef struct jit_optimizations {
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
} jit_optimizations;
#define jit_optimizations_NONE (jit_optimizations){ .fold_flags = false, .packed_bits = false, .common_subexpressions = false, .known_location = false, .reassociate = false, .fold_mask = false, .dead_code = false, .fuse_branch = false, .forward_stores = false, .conditional_jump_stores = false }
#define jit_optimizations_INLINE (jit_optimizations){ .fold_flags = true, .packed_bits = true, .common_subexpressions = true, .known_location = true, .reassociate = true, .fold_mask = true, .dead_code = true, .fuse_branch = true, .forward_stores = true, .conditional_jump_stores = false }

typedef uint32_t jit_instruction_id;

enum jit_value_Tag
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_VALUE_RESULT,
  JIT_VALUE_FLAGS,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_value_Tag jit_value_Tag;
#else
typedef uint32_t jit_value_Tag;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

typedef struct jit_value {
  jit_value_Tag tag;
  union {
    struct {
      jit_instruction_id result;
    };
    struct {
      jit_instruction_id flags;
    };
  };
} jit_value;

typedef uint16_t jit_slot;

typedef struct jit_slot_set {
  uint64_t _0[4];
} jit_slot_set;


typedef struct jit_value_pair {
  struct jit_value result;
  struct jit_value flags;
} jit_value_pair;

typedef uint32_t jit_host_function;

typedef struct jit_effects {
  struct jit_slot_set reads;
  struct jit_slot_set writes;
  bool may_exit;
} jit_effects;

typedef struct jit_config {
  jit_memory_access access;
  uint32_t dispatch_shift;
  uint32_t fault_patch_threshold;
  bool linking;
  size_t arena_capacity;
  size_t max_block_instructions;
  struct jit_effects memory_effects;
  struct jit_slot_set pinned;
  struct jit_optimizations optimizations;
} jit_config;

typedef struct jit_callbacks {
  uint8_t *user_context;
  uint64_t (*read)(uint8_t*, uint64_t, uint32_t);
  void (*write)(uint8_t*, uint64_t, uint32_t, uint64_t);
} jit_callbacks;

typedef struct jit_data_memory {
  jit_memory_access kind;
  uint32_t page_shift;
  uint8_t *base;
  size_t size;
  struct jit_callbacks callbacks;
  const size_t *page_table;
} jit_data_memory;

enum jit_fault_result_Tag
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  JIT_FAULT_RESULT_HANDLED,
  JIT_FAULT_RESULT_REDIRECT,
  JIT_FAULT_RESULT_NOT_OURS,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum jit_fault_result_Tag jit_fault_result_Tag;
#else
typedef uint32_t jit_fault_result_Tag;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

typedef struct jit_fault_redirect {
  const uint8_t *target;
  const uint8_t *return_address;
} jit_fault_redirect;

typedef struct jit_fault_result {
  jit_fault_result_Tag tag;
  union {
    jit_fault_redirect REDIRECT;
  };
} jit_fault_result;

typedef struct jit_instruction {
  uint64_t words[4];
} jit_instruction;

typedef bool (*jit_decode_fn)(void*, const struct jit_code*, uint64_t, struct jit_instruction*);

typedef bool (*jit_next_fn)(void*, uint64_t, const struct jit_instruction*, uint64_t*);

typedef bool (*jit_ends_block_fn)(void*, const struct jit_instruction*);

typedef void (*jit_translate_fn)(void*, struct jit_builder*, const struct jit_instruction*, uint64_t);

typedef void (*jit_finish_block_fn)(void*, struct jit_builder*, uint64_t);

typedef struct jit_frontend {
  void *user;
  jit_decode_fn decode;
  jit_next_fn next;
  jit_ends_block_fn ends_block;
  jit_translate_fn translate;
  jit_finish_block_fn finish_block;
  void (*begin_block)(void*, struct jit_builder*, uint64_t);
  void (*write_location)(void*, void*, uint64_t);
  void (*destroy)(void*);
} jit_frontend;

typedef struct jit_code_source {
  uint64_t base;
  const uint8_t *bytes;
  size_t length;
  void *user;
  bool (*read)(void*, uint64_t, uint8_t*, size_t);
  void (*code_dependencies)(void*, uint64_t, size_t, struct jit_dependencies*);
} jit_code_source;

typedef uint64_t jit_code_dependency;

typedef struct jit_fault_statistics {
  uint64_t redirected;
  uint64_t patched_calls;
  uint64_t stubs;
  uint64_t stub_calls;
} jit_fault_statistics;

typedef struct jit_listing {
  char *gir;
  char *mir;
  uint8_t *code;
  size_t code_length;
} jit_listing;

typedef void (*jit_host_fn)(void);

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

struct jit_builder *jit_builder_new(const struct jit_guest *guest,
                                    const struct jit_optimizations *optimizations);

void jit_builder_free(struct jit_builder *builder);

void jit_builder_reset(struct jit_builder *builder);

char *jit_builder_display(const struct jit_builder *builder, const struct jit_guest *guest);

bool jit_is_terminated(const struct jit_builder *builder);

bool jit_const_value(const struct jit_builder *builder, struct jit_value value, uint64_t *out);

void jit_set_name(struct jit_builder *builder, const char *name);

void jit_set_comment(struct jit_builder *builder, const char *comment);

void jit_comment(struct jit_builder *builder, struct jit_value value, const char *comment);

struct jit_value jit_iconst(struct jit_builder *builder, jit_type ty, uint64_t value);

struct jit_value jit_bconst(struct jit_builder *builder, bool value);

struct jit_value jit_get_state(struct jit_builder *builder, jit_slot slot);

void jit_set_state(struct jit_builder *builder, jit_slot slot, struct jit_value value);

void jit_assume(struct jit_builder *builder, jit_slot slot, uint64_t value);

void jit_set_transient(struct jit_builder *builder, struct jit_slot_set slots);

void jit_synchronize_state(struct jit_builder *builder);

void jit_flush(struct jit_builder *builder, struct jit_slot_set slots);

struct jit_value jit_bswap(struct jit_builder *builder, struct jit_value value, uint32_t size);

struct jit_value jit_binary(struct jit_builder *builder,
                            jit_opcode opcode,
                            struct jit_value a,
                            struct jit_value b);

struct jit_value_pair jit_binary_flags(struct jit_builder *builder,
                                       jit_opcode opcode,
                                       struct jit_value a,
                                       struct jit_value b);

struct jit_value jit_ternary(struct jit_builder *builder,
                             jit_opcode opcode,
                             struct jit_value a,
                             struct jit_value b,
                             struct jit_value carry);

struct jit_value_pair jit_ternary_flags(struct jit_builder *builder,
                                        jit_opcode opcode,
                                        struct jit_value a,
                                        struct jit_value b,
                                        struct jit_value carry);

struct jit_value jit_fcmp(struct jit_builder *builder,
                          jit_float_condition condition,
                          struct jit_value a,
                          struct jit_value b);

struct jit_value jit_multiply_add(struct jit_builder *builder,
                                  jit_opcode opcode,
                                  struct jit_value a,
                                  struct jit_value b,
                                  struct jit_value addend);

struct jit_value jit_float_unary(struct jit_builder *builder,
                                 jit_opcode opcode,
                                 jit_type ty,
                                 struct jit_value source);

struct jit_value jit_float_binary(struct jit_builder *builder,
                                  jit_opcode opcode,
                                  struct jit_value a,
                                  struct jit_value b);

struct jit_value jit_shuffle(struct jit_builder *builder,
                             struct jit_value a,
                             struct jit_value b,
                             uint8_t selector);

struct jit_value jit_extract_lane(struct jit_builder *builder,
                                  struct jit_value vector,
                                  uint32_t lane);

struct jit_value jit_iadd(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_isub(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_imul(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_iadc(struct jit_builder *builder,
                          struct jit_value a,
                          struct jit_value b,
                          struct jit_value carry);

struct jit_value jit_isbc(struct jit_builder *builder,
                          struct jit_value a,
                          struct jit_value b,
                          struct jit_value carry);

struct jit_value jit_band(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_bor(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_bxor(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_shl(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_lshr(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_ashr(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_rotr(struct jit_builder *builder, struct jit_value a, struct jit_value b);

struct jit_value jit_bnot(struct jit_builder *builder, struct jit_value a);

struct jit_value jit_zext(struct jit_builder *builder, jit_type ty, struct jit_value a);

struct jit_value jit_sext(struct jit_builder *builder, jit_type ty, struct jit_value a);

struct jit_value jit_trunc(struct jit_builder *builder, jit_type ty, struct jit_value a);

struct jit_value jit_clz(struct jit_builder *builder, struct jit_value a);

struct jit_value jit_icmp(struct jit_builder *builder,
                          jit_condition condition,
                          struct jit_value a,
                          struct jit_value b);

struct jit_value jit_test_flags(struct jit_builder *builder,
                                struct jit_value flags,
                                jit_flag_condition condition);

struct jit_value jit_select(struct jit_builder *builder,
                            struct jit_value condition,
                            struct jit_value a,
                            struct jit_value b);

struct jit_value jit_sign_extend_inreg(struct jit_builder *builder,
                                       struct jit_value value,
                                       uint32_t source_bits);

struct jit_value jit_align_down(struct jit_builder *builder,
                                struct jit_value value,
                                uint64_t alignment);

struct jit_value jit_not(struct jit_builder *builder, struct jit_value predicate);

struct jit_value jit_test_bits(struct jit_builder *builder, struct jit_value value, uint64_t mask);

struct jit_value jit_insert_bits(struct jit_builder *builder,
                                 struct jit_value base,
                                 struct jit_value positioned_value,
                                 uint64_t mask);

void jit_define_bit_predicate(struct jit_builder *builder,
                              struct jit_value value,
                              uint32_t bit,
                              struct jit_value predicate);

struct jit_value jit_load(struct jit_builder *builder,
                          jit_type ty,
                          uint32_t size,
                          struct jit_value address);

void jit_store(struct jit_builder *builder,
               uint32_t size,
               struct jit_value address,
               struct jit_value value);

struct jit_value jit_load_host(struct jit_builder *builder,
                               jit_type ty,
                               uint32_t size,
                               struct jit_value address);

void jit_store_host(struct jit_builder *builder,
                    uint32_t size,
                    struct jit_value address,
                    struct jit_value value);

struct jit_value jit_state_address(struct jit_builder *builder);

struct jit_value jit_call(struct jit_builder *builder,
                          jit_host_function function,
                          const struct jit_value *arguments,
                          size_t argument_count);

struct jit_value jit_call_if(struct jit_builder *builder,
                             struct jit_value condition,
                             jit_host_function function,
                             const struct jit_value *arguments,
                             size_t argument_count);

void jit_exit(struct jit_builder *builder);

void jit_exit_if(struct jit_builder *builder, struct jit_value condition);

void jit_jump(struct jit_builder *builder, uint64_t target);

void jit_jump_if(struct jit_builder *builder, struct jit_value condition, uint64_t target);

void jit_branch(struct jit_builder *builder,
                struct jit_value condition,
                uint64_t taken,
                uint64_t fallthrough);

void jit_jump_indirect(struct jit_builder *builder, struct jit_value target);

void jit_jump_return(struct jit_builder *builder, struct jit_value target);

void jit_push_return(struct jit_builder *builder, uint64_t target);

enum jit_status jit_compiler_new(const struct jit_guest *guest,
                                 const struct jit_config *config,
                                 size_t state_size,
                                 struct jit_compiler **out);

void jit_compiler_free(struct jit_compiler *compiler);

enum jit_status jit_compile(struct jit_compiler *compiler,
                            const struct jit_builder *builder,
                            const struct jit_data_memory *memory,
                            struct jit_block **out);

void jit_block_free(struct jit_block *block);

void jit_block_run(const struct jit_block *block,
                   void *state,
                   const struct jit_data_memory *memory);

const uint8_t *jit_block_code(const struct jit_block *block, size_t *length);

enum jit_status jit_block_handle_fault(const struct jit_block *block,
                                       const uint8_t *instruction_address,
                                       const uint8_t *fault_address,
                                       struct jit_fault_result *out);

enum jit_status jit_engine_new(const struct jit_guest *guest,
                               const struct jit_frontend *frontend,
                               const struct jit_config *config,
                               const struct jit_data_memory *memory,
                               size_t state_size,
                               struct jit_engine **out);

void jit_engine_free(struct jit_engine *engine);

enum jit_status jit_run(struct jit_engine *engine,
                        const struct jit_code_source *code,
                        uint64_t at,
                        void *state);

enum jit_status jit_run_cached(struct jit_engine *engine,
                               uint64_t at,
                               void *state,
                               bool *exited,
                               uint64_t *next);

enum jit_status jit_precompile(struct jit_engine *engine,
                               const struct jit_code_source *code,
                               uint64_t at,
                               bool *compiled);

size_t jit_engine_block_count(const struct jit_engine *engine);

const uint8_t *jit_engine_code(const struct jit_engine *engine, uint64_t at, size_t *length);

enum jit_status jit_invalidate(struct jit_engine *engine, uint64_t at, size_t *removed);

enum jit_status jit_invalidate_dependency(struct jit_engine *engine,
                                          jit_code_dependency dependency,
                                          size_t *removed);

enum jit_status jit_engine_clear(struct jit_engine *engine);

enum jit_status jit_engine_handle_fault(const struct jit_engine *engine,
                                        const uint8_t *instruction_address,
                                        const uint8_t *fault_address,
                                        struct jit_fault_result *out);

struct jit_fault_statistics jit_engine_fault_statistics(const struct jit_engine *engine);

enum jit_status jit_engine_listing(struct jit_engine *engine,
                                   const struct jit_code_source *code,
                                   uint64_t at,
                                   struct jit_listing *out);

void jit_listing_free(struct jit_listing *listing);

const char *jit_last_error(void);

void jit_string_free(char *text);

struct jit_guest *jit_guest_new(void);

void jit_guest_free(struct jit_guest *guest);

jit_slot jit_guest_add_slot(struct jit_guest *guest, const char *name, jit_type ty, size_t offset);

jit_slot jit_guest_add_narrow_slot(struct jit_guest *guest,
                                   const char *name,
                                   jit_type ty,
                                   uint32_t size,
                                   size_t offset);

jit_host_function jit_guest_add_host(struct jit_guest *guest,
                                     const char *name,
                                     jit_host_fn function,
                                     const jit_type *parameters,
                                     size_t parameter_count,
                                     jit_type return_type,
                                     struct jit_effects effects);

void jit_guest_set_memory(struct jit_guest *guest, jit_endian endian, uint8_t address_bits);

char *jit_guest_display(const struct jit_guest *guest);

struct jit_data_memory jit_memory_callbacks(struct jit_callbacks callbacks);

struct jit_data_memory jit_memory_direct(uint8_t *base, size_t size);

struct jit_data_memory jit_memory_fastmem(uint8_t *base,
                                          size_t size,
                                          struct jit_callbacks callbacks,
                                          const size_t *page_table,
                                          uint32_t page_shift);

bool jit_code_read(const struct jit_code *code, uint64_t address, uint8_t *buffer, size_t length);

void jit_dependencies_push(struct jit_dependencies *dependencies, jit_code_dependency dependency);

struct jit_value jit_value_none(void);

bool jit_value_is_none(struct jit_value value);

struct jit_slot_set jit_slot_set_empty(void);

struct jit_slot_set jit_slot_set_all(void);

void jit_slot_set_insert(struct jit_slot_set *set, jit_slot slot);

struct jit_effects jit_effects_none(void);

struct jit_effects jit_effects_all(void);

struct jit_config jit_config_default(void);

struct jit_optimizations jit_optimizations_default(void);

struct jit_optimizations jit_optimizations_none(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* JITASTIC_H */
