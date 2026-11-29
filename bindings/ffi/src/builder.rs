use std::ffi::c_char;

use jitastic::jit_gir::{
    Condition, FlagCondition, FloatCondition, FunctionBuilder, HostFunctionId, Opcode,
    Optimizations, Slot, SlotSet, Type, Value,
};

use crate::guest::CGuest;
use crate::types::{ValuePair, c_string, raw_slice, text};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_builder_new(
    guest: *const CGuest,
    optimizations: *const Optimizations,
) -> *mut FunctionBuilder {
    let guest = unsafe { &*guest }.build();
    let optimizations = unsafe { optimizations.as_ref() }
        .copied()
        .unwrap_or_default();

    Box::into_raw(Box::new(FunctionBuilder::new(&guest, optimizations)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_builder_free(builder: *mut FunctionBuilder) {
    if !builder.is_null() {
        drop(unsafe { Box::from_raw(builder) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_builder_reset(builder: *mut FunctionBuilder) {
    unsafe { &mut *builder }.reset();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_builder_display(
    builder: *const FunctionBuilder,
    guest: *const CGuest,
) -> *mut c_char {
    let builder = unsafe { &*builder };
    let guest = unsafe { &*guest };
    let text = builder.function().display(&guest.host_functions);

    c_string(text).into_raw()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_is_terminated(builder: *const FunctionBuilder) -> bool {
    unsafe { &*builder }.is_terminated()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_const_value(
    builder: *const FunctionBuilder,
    value: Value,
    out: *mut u64,
) -> bool {
    match unsafe { &*builder }.const_value(value) {
        Some(constant) => {
            unsafe { out.write(constant) };
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_set_name(builder: *mut FunctionBuilder, name: *const c_char) {
    unsafe { &mut *builder }.set_name(unsafe { text(name) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_set_comment(builder: *mut FunctionBuilder, comment: *const c_char) {
    unsafe { &mut *builder }.set_comment(unsafe { text(comment) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_comment(
    builder: *mut FunctionBuilder,
    value: Value,
    comment: *const c_char,
) {
    unsafe { &mut *builder }.comment(value, unsafe { text(comment) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_iconst(builder: *mut FunctionBuilder, ty: Type, value: u64) -> Value {
    unsafe { &mut *builder }.iconst(ty, value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_bconst(builder: *mut FunctionBuilder, value: bool) -> Value {
    unsafe { &mut *builder }.bconst(value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_get_state(builder: *mut FunctionBuilder, slot: Slot) -> Value {
    unsafe { &mut *builder }.get_state(slot)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_set_state(builder: *mut FunctionBuilder, slot: Slot, value: Value) {
    unsafe { &mut *builder }.set_state(slot, value);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_assume(builder: *mut FunctionBuilder, slot: Slot, value: u64) {
    unsafe { &mut *builder }.assume(slot, value);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_set_transient(builder: *mut FunctionBuilder, slots: SlotSet) {
    unsafe { &mut *builder }.set_transient(slots);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_synchronize_state(builder: *mut FunctionBuilder) {
    unsafe { &mut *builder }.synchronize_state();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_flush(builder: *mut FunctionBuilder, slots: SlotSet) {
    unsafe { &mut *builder }.flush(slots);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_bswap(
    builder: *mut FunctionBuilder,
    value: Value,
    size: u32,
) -> Value {
    unsafe { &mut *builder }.bswap(value, size)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_binary(
    builder: *mut FunctionBuilder,
    opcode: Opcode,
    a: Value,
    b: Value,
) -> Value {
    unsafe { &mut *builder }.binary(opcode, a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_binary_flags(
    builder: *mut FunctionBuilder,
    opcode: Opcode,
    a: Value,
    b: Value,
) -> ValuePair {
    unsafe { &mut *builder }.binary_flags(opcode, a, b).into()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_ternary(
    builder: *mut FunctionBuilder,
    opcode: Opcode,
    a: Value,
    b: Value,
    carry: Value,
) -> Value {
    unsafe { &mut *builder }.ternary(opcode, a, b, carry)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_ternary_flags(
    builder: *mut FunctionBuilder,
    opcode: Opcode,
    a: Value,
    b: Value,
    carry: Value,
) -> ValuePair {
    unsafe { &mut *builder }
        .ternary_flags(opcode, a, b, carry)
        .into()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_fcmp(
    builder: *mut FunctionBuilder,
    condition: FloatCondition,
    a: Value,
    b: Value,
) -> Value {
    unsafe { &mut *builder }.fcmp(condition, a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_multiply_add(
    builder: *mut FunctionBuilder,
    opcode: Opcode,
    a: Value,
    b: Value,
    addend: Value,
) -> Value {
    unsafe { &mut *builder }.multiply_add(opcode, a, b, addend)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_float_unary(
    builder: *mut FunctionBuilder,
    opcode: Opcode,
    ty: Type,
    source: Value,
) -> Value {
    unsafe { &mut *builder }.float_unary(opcode, ty, source)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_float_binary(
    builder: *mut FunctionBuilder,
    opcode: Opcode,
    a: Value,
    b: Value,
) -> Value {
    unsafe { &mut *builder }.float_binary(opcode, a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_shuffle(
    builder: *mut FunctionBuilder,
    a: Value,
    b: Value,
    selector: u8,
) -> Value {
    unsafe { &mut *builder }.shuffle(a, b, selector)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_extract_lane(
    builder: *mut FunctionBuilder,
    vector: Value,
    lane: u32,
) -> Value {
    unsafe { &mut *builder }.extract_lane(vector, lane)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_iadd(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.iadd(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_isub(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.isub(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_imul(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.imul(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_iadc(
    builder: *mut FunctionBuilder,
    a: Value,
    b: Value,
    carry: Value,
) -> Value {
    unsafe { &mut *builder }.iadc(a, b, carry)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_isbc(
    builder: *mut FunctionBuilder,
    a: Value,
    b: Value,
    carry: Value,
) -> Value {
    unsafe { &mut *builder }.isbc(a, b, carry)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_band(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.band(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_bor(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.bor(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_bxor(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.bxor(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_shl(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.shl(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_lshr(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.lshr(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_ashr(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.ashr(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_rotr(builder: *mut FunctionBuilder, a: Value, b: Value) -> Value {
    unsafe { &mut *builder }.rotr(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_bnot(builder: *mut FunctionBuilder, a: Value) -> Value {
    unsafe { &mut *builder }.bnot(a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_zext(builder: *mut FunctionBuilder, ty: Type, a: Value) -> Value {
    unsafe { &mut *builder }.zext(ty, a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_sext(builder: *mut FunctionBuilder, ty: Type, a: Value) -> Value {
    unsafe { &mut *builder }.sext(ty, a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_trunc(builder: *mut FunctionBuilder, ty: Type, a: Value) -> Value {
    unsafe { &mut *builder }.trunc(ty, a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_clz(builder: *mut FunctionBuilder, a: Value) -> Value {
    unsafe { &mut *builder }.clz(a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_icmp(
    builder: *mut FunctionBuilder,
    condition: Condition,
    a: Value,
    b: Value,
) -> Value {
    unsafe { &mut *builder }.icmp(condition, a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_test_flags(
    builder: *mut FunctionBuilder,
    flags: Value,
    condition: FlagCondition,
) -> Value {
    unsafe { &mut *builder }.test_flags(flags, condition)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_select(
    builder: *mut FunctionBuilder,
    condition: Value,
    a: Value,
    b: Value,
) -> Value {
    unsafe { &mut *builder }.select(condition, a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_sign_extend_inreg(
    builder: *mut FunctionBuilder,
    value: Value,
    source_bits: u32,
) -> Value {
    unsafe { &mut *builder }.sign_extend_inreg(value, source_bits)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_align_down(
    builder: *mut FunctionBuilder,
    value: Value,
    alignment: u64,
) -> Value {
    unsafe { &mut *builder }.align_down(value, alignment)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_not(builder: *mut FunctionBuilder, predicate: Value) -> Value {
    unsafe { &mut *builder }.not(predicate)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_test_bits(
    builder: *mut FunctionBuilder,
    value: Value,
    mask: u64,
) -> Value {
    unsafe { &mut *builder }.test_bits(value, mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_insert_bits(
    builder: *mut FunctionBuilder,
    base: Value,
    positioned_value: Value,
    mask: u64,
) -> Value {
    let builder = unsafe { &mut *builder };
    builder.insert_bits(base, positioned_value, mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_define_bit_predicate(
    builder: *mut FunctionBuilder,
    value: Value,
    bit: u32,
    predicate: Value,
) {
    unsafe { &mut *builder }.define_bit_predicate(value, bit, predicate);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_load(
    builder: *mut FunctionBuilder,
    ty: Type,
    size: u32,
    address: Value,
) -> Value {
    unsafe { &mut *builder }.load(ty, size, address)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_store(
    builder: *mut FunctionBuilder,
    size: u32,
    address: Value,
    value: Value,
) {
    unsafe { &mut *builder }.store(size, address, value);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_load_host(
    builder: *mut FunctionBuilder,
    ty: Type,
    size: u32,
    address: Value,
) -> Value {
    unsafe { &mut *builder }.load_host(ty, size, address)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_store_host(
    builder: *mut FunctionBuilder,
    size: u32,
    address: Value,
    value: Value,
) {
    unsafe { &mut *builder }.store_host(size, address, value);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_state_address(builder: *mut FunctionBuilder) -> Value {
    unsafe { &mut *builder }.state_address()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_call(
    builder: *mut FunctionBuilder,
    function: HostFunctionId,
    arguments: *const Value,
    argument_count: usize,
) -> Value {
    let arguments = unsafe { raw_slice(arguments, argument_count) };
    unsafe { &mut *builder }
        .call(function, arguments)
        .unwrap_or(Value::NONE)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_call_if(
    builder: *mut FunctionBuilder,
    condition: Value,
    function: HostFunctionId,
    arguments: *const Value,
    argument_count: usize,
) -> Value {
    let builder = unsafe { &mut *builder };
    let arguments = unsafe { raw_slice(arguments, argument_count) };

    builder
        .call_if(condition, function, arguments)
        .unwrap_or(Value::NONE)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_exit(builder: *mut FunctionBuilder) {
    unsafe { &mut *builder }.exit();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_exit_if(builder: *mut FunctionBuilder, condition: Value) {
    unsafe { &mut *builder }.exit_if(condition);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_jump(builder: *mut FunctionBuilder, target: u64) {
    unsafe { &mut *builder }.jump(target);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_jump_if(builder: *mut FunctionBuilder, condition: Value, target: u64) {
    unsafe { &mut *builder }.jump_if(condition, target);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_branch(
    builder: *mut FunctionBuilder,
    condition: Value,
    taken: u64,
    fallthrough: u64,
) {
    unsafe { &mut *builder }.branch(condition, taken, fallthrough);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_jump_indirect(builder: *mut FunctionBuilder, target: Value) {
    unsafe { &mut *builder }.jump_indirect(target);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_jump_return(builder: *mut FunctionBuilder, target: Value) {
    unsafe { &mut *builder }.jump_return(target);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_push_return(builder: *mut FunctionBuilder, target: u64) {
    unsafe { &mut *builder }.push_return(target);
}
