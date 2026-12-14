mod predicates;

use rustc_hash::FxHashMap;

use crate::ir::sign_extend;
use crate::{
    Call, Condition, FlagCondition, Function, Guest, GuestLayout, GuestMemory, HostFunctionId,
    HostFunctions, Instruction, InstructionId, Location, Opcode, Optimizations, Simplified, Slot,
    SlotSet, Type, Value,
};

const FITS_DEPTH: u32 = 4;

#[derive(Clone, Copy, Debug)]
struct CachedAccess {
    address: Value,
    size: u32,
    value: Value,
    dirty: bool,
}

#[derive(Debug)]
pub struct FunctionBuilder {
    layout: GuestLayout,
    host: HostFunctions,
    memory: Option<GuestMemory>,
    optimizations: Optimizations,
    function: Function,
    cache: Vec<Option<Value>>,
    dirty: SlotSet,
    masks: Vec<Value>,
    cached: Option<CachedAccess>,
    ram: Option<Box<[Option<CachedAccess>; 4]>>,
    assumed: SlotSet,
    transient: SlotSet,
    expressions: FxHashMap<(Opcode, Type, [Value; 3], u32), Value>,
    bit_predicates: FxHashMap<(Value, u32), Option<Value>>,
    flag_predicates: FxHashMap<Value, (Value, FlagCondition)>,
    insertions: FxHashMap<Value, (Value, Vec<(u64, Value)>)>,
    consts: FxHashMap<(Type, u64), Value>,
}

impl FunctionBuilder {
    pub fn new(guest: &Guest, optimizations: Optimizations) -> Self {
        let layout = &guest.layout;

        assert!(
            layout.slots.len() <= SlotSet::CAPACITY,
            "too many slots for SlotSet"
        );

        Self {
            layout: layout.clone(),
            host: guest.host_functions.clone(),
            memory: guest.memory,
            optimizations,
            function: Function::default(),
            cache: vec![None; layout.slots.len()],
            dirty: SlotSet::empty(),
            masks: Vec::new(),
            cached: None,
            ram: None,
            assumed: SlotSet::empty(),
            transient: SlotSet::empty(),
            expressions: FxHashMap::default(),
            bit_predicates: FxHashMap::default(),
            flag_predicates: FxHashMap::default(),
            insertions: FxHashMap::default(),
            consts: FxHashMap::default(),
        }
    }

    pub fn reset(&mut self) {
        self.function.clear();
        self.cache.fill(None);
        self.dirty.clear();
        self.masks.clear();
        self.forget_accesses();
        self.assumed.clear();
        self.transient.clear();
        self.consts.clear();
        self.expressions.clear();
        self.bit_predicates.clear();
        self.flag_predicates.clear();
        self.insertions.clear();
    }

    pub fn function(&self) -> &Function {
        &self.function
    }

    pub fn optimizations(&self) -> Optimizations {
        self.optimizations
    }

    pub fn is_terminated(&self) -> bool {
        self.function.is_terminated()
    }

    pub fn const_value(&self, value: Value) -> Option<u64> {
        self.function.const_value(value)
    }

    pub fn set_name(&mut self, name: impl Into<String>) {
        self.function.name = name.into();
    }

    pub fn set_comment(&mut self, comment: impl Into<String>) {
        self.function.comment = Some(comment.into());
    }

    pub fn comment(&mut self, instruction: impl Into<InstructionId>, comment: impl Into<String>) {
        let instruction = instruction.into();

        assert!(
            (instruction.0 as usize) < self.function.instructions.len(),
            "invalid instruction id"
        );

        self.function
            .instruction_comments
            .insert(instruction, comment.into());
    }

    pub fn set_transient(&mut self, slots: SlotSet) {
        self.transient = slots;
    }

    pub fn assume(&mut self, slot: Slot, value: u64) {
        if !self.optimizations.known_location {
            return;
        }

        let ty = self.layout.slot(slot).ty;
        let constant = self.iconst(ty, value);

        self.set_state(slot, constant);
        self.assumed.insert(slot);
    }

    pub fn iconst(&mut self, ty: Type, value: u64) -> Value {
        debug_assert!(ty.is_int_or_bool(), "expected integer or boolean type");

        let value = value & ty.mask();

        let entry = self.consts.entry((ty, value));
        *entry.or_insert_with(|| self.function.push_const(ty, value))
    }

    pub fn bconst(&mut self, value: bool) -> Value {
        self.iconst(Type::Bool, value.into())
    }

    pub fn get_state(&mut self, slot: Slot) -> Value {
        if let Some(cached) = self.cache[slot.index()] {
            return cached;
        }

        let ty = self.layout.slot(slot).ty;
        let value = self.emit(Opcode::GetState, ty, [Value::NONE; 3], slot.0.into());

        self.cache[slot.index()] = Some(value);
        value
    }

    pub fn get_state_after_memory(&mut self, slot: Slot) -> Value {
        self.flush(SlotSet::from_iter([slot]));
        self.cache[slot.index()] = None;

        self.get_state(slot)
    }

    pub fn set_state(&mut self, slot: Slot, value: Value) {
        let layout = self.layout.slot(slot);
        let ty = layout.ty;
        assert_eq!(ty, self.function.value_type(value), "slot type mismatch");

        let value = if layout.is_narrow() && !self.fits(value, layout.size * 8, FITS_DEPTH) {
            let mask = self.iconst(ty, layout.storage_mask());
            self.band(value, mask)
        } else {
            value
        };

        self.assumed.remove(slot);
        self.cache[slot.index()] = Some(value);
        self.dirty.insert(slot);
    }

    fn fits(&self, value: Value, bits: u32, depth: u32) -> bool {
        if let Some(constant) = self.const_value(value) {
            return constant >> bits == 0;
        }

        let Value::Result(_) = value else {
            return false;
        };

        let instruction = *self.function.instruction(value);
        let [a, b, _] = instruction.args;
        let depth = depth.saturating_sub(1);

        match instruction.opcode {
            Opcode::GetState => self.layout.slot(instruction.slot()).size * 8 <= bits,
            Opcode::LoadHost | Opcode::Bswap => instruction.imm * 8 <= bits,
            Opcode::Zext => self.function.value_type(a).bits() <= bits,
            Opcode::Lshr => self.const_value(b).is_some_and(|shift| {
                shift < u64::from(instruction.ty.bits())
                    && instruction.ty.bits() - shift as u32 <= bits
            }),
            _ if depth == 0 => false,
            Opcode::Band => self.fits(a, bits, depth) || self.fits(b, bits, depth),
            Opcode::Bor | Opcode::Bxor => self.fits(a, bits, depth) && self.fits(b, bits, depth),
            Opcode::Select => self.fits(a, bits, depth) && self.fits(b, bits, depth),
            _ => false,
        }
    }

    fn flush_memory(&mut self) {
        let Some(cached) = self.cached.as_mut() else {
            return;
        };

        if !cached.dirty {
            return;
        }

        cached.dirty = false;

        let CachedAccess {
            address,
            size,
            value,
            ..
        } = *cached;

        self.emit(
            Opcode::Store,
            Type::Void,
            [address, value, Value::NONE],
            size,
        );
    }

    fn write_back(&mut self, jumping: bool) {
        self.flush_memory();

        let kept = if jumping {
            self.assumed.union(self.transient)
        } else {
            SlotSet::empty()
        };

        self.write_slots(self.dirty.difference(kept));
    }

    fn write_slots(&mut self, written: SlotSet) {
        self.dirty = self.dirty.difference(written);

        for slot in written.iter() {
            let value = self.cache[slot.index()].expect("dirty slot has a cached value");

            self.emit(
                Opcode::SetState,
                Type::Void,
                [value, Value::NONE, Value::NONE],
                slot.0.into(),
            );
        }
    }

    fn write_slots_if(&mut self, condition: Value, written: SlotSet) {
        for slot in written.iter() {
            let value = self.cache[slot.index()].expect("dirty slot has a cached value");

            self.emit(
                Opcode::SetStateIf,
                Type::Void,
                [value, condition, Value::NONE],
                slot.0.into(),
            );
        }
    }

    pub fn synchronize_state(&mut self) {
        self.write_back(false);
        self.cache.fill(None);
        self.forget_accesses();
        self.assumed.clear();
    }

    pub fn flush(&mut self, slots: SlotSet) {
        self.flush_memory();
        self.write_slots(self.dirty.intersection(slots));
    }

    pub fn bswap(&mut self, value: Value, size: u32) -> Value {
        let ty = self.function.value_type(value);
        assert!(
            ty.is_int() && ty.is_valid_access_size(size),
            "invalid byte swap width"
        );

        if let Some(constant) = self.const_value(value) {
            let swapped = match size {
                1 => constant & u8::MAX as u64,
                2 => (constant as u16).swap_bytes() as u64,
                4 => (constant as u32).swap_bytes() as u64,
                8 => constant.swap_bytes(),
                _ => unreachable!(),
            };
            return self.iconst(ty, swapped);
        }

        self.emit(Opcode::Bswap, ty, [value, Value::NONE, Value::NONE], size)
    }

    pub fn binary(&mut self, opcode: Opcode, a: Value, b: Value) -> Value {
        debug_assert!(opcode.is_binary(), "expected binary opcode");

        let ty = self.function.value_type(a);

        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        debug_assert!(
            ty.is_int() || (ty == Type::Bool && opcode.is_bitwise()),
            "invalid binary operand type"
        );

        if self.optimizations.packed_bits
            && ty == Type::Bool
            && let Some(value) = self.combine_predicates(opcode, a, b)
        {
            return value;
        }

        match self.function.simplify_binary(opcode, a, b) {
            Simplified::Value(value) => value,
            Simplified::Const(value) => self.iconst(ty, value),
            Simplified::Operands(a, b) => match self.fold(opcode, ty, a, b) {
                Some(value) => value,
                None => self.emit(opcode, ty, [a, b, Value::NONE], 0),
            },
        }
    }

    pub fn fcmp(&mut self, condition: crate::FloatCondition, a: Value, b: Value) -> Value {
        let ty = self.function.value_type(a);
        debug_assert!(ty.is_float(), "unsupported floating point type");
        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        self.emit(
            Opcode::Fcmp,
            Type::Bool,
            [a, b, Value::NONE],
            condition as u32,
        )
    }

    pub fn multiply_add(&mut self, opcode: Opcode, a: Value, b: Value, addend: Value) -> Value {
        debug_assert!(opcode.is_multiply_add(), "expected multiply-add opcode");
        let ty = self.function.value_type(a);
        debug_assert!(ty.is_float(), "unsupported floating point type");
        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        debug_assert_eq!(ty, self.function.value_type(addend), "addend type mismatch");
        self.emit(opcode, ty, [a, b, addend], 0)
    }

    pub fn float_unary(&mut self, opcode: Opcode, ty: Type, source: Value) -> Value {
        let from = self.function.value_type(source);
        debug_assert!(
            opcode.converts(from, ty),
            "invalid floating point unary operation"
        );
        self.emit(opcode, ty, [source, Value::NONE, Value::NONE], 0)
    }

    pub fn float_binary(&mut self, opcode: Opcode, a: Value, b: Value) -> Value {
        debug_assert!(
            opcode.is_float_binary(),
            "expected floating point binary opcode"
        );
        let ty = self.function.value_type(a);
        debug_assert!(
            ty.is_float() || ty.is_vector(),
            "unsupported floating point type"
        );
        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        self.emit(opcode, ty, [a, b, Value::NONE], 0)
    }

    pub fn shuffle(&mut self, a: Value, b: Value, selector: u8) -> Value {
        for value in [a, b] {
            debug_assert!(
                matches!(self.function.value_type(value), Type::F32 | Type::F32X4),
                "shuffle operands must hold f32 lanes"
            );
        }

        self.emit(
            Opcode::Shuffle,
            Type::F32X4,
            [a, b, Value::NONE],
            u32::from(selector),
        )
    }

    pub fn extract_lane(&mut self, vector: Value, lane: u32) -> Value {
        debug_assert_eq!(
            self.function.value_type(vector),
            Type::F32X4,
            "expected an f32x4 vector"
        );
        assert!(lane < 4, "lane out of range");
        self.emit(
            Opcode::ExtractLane,
            Type::F32,
            [vector, Value::NONE, Value::NONE],
            lane,
        )
    }

    pub fn binary_flags(&mut self, opcode: Opcode, a: Value, b: Value) -> (Value, Value) {
        debug_assert!(
            opcode.is_binary() && opcode.supports_flags(),
            "unsupported flag producer"
        );

        let ty = self.function.value_type(a);
        debug_assert!(ty.is_int(), "expected integer operands");
        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");

        let swap = opcode.is_commutative()
            && self.const_value(a).is_some()
            && self.const_value(b).is_none();
        let (a, b) = if swap { (b, a) } else { (a, b) };
        let result = self.emit(opcode, ty, [a, b, Value::NONE], 0);

        let flags = Value::Flags(result.into());
        let simplified = if self.optimizations.fold_flags {
            match self.function.simplify_binary(opcode, a, b) {
                Simplified::Const(value) => self.iconst(ty, value),
                Simplified::Value(value) => value,
                Simplified::Operands(..) => result,
            }
        } else {
            result
        };

        (simplified, flags)
    }

    pub fn ternary(&mut self, opcode: Opcode, a: Value, b: Value, carry: Value) -> Value {
        debug_assert!(
            matches!(opcode, Opcode::Iadc | Opcode::Isbc),
            "expected carry opcode"
        );

        let ty = self.function.value_type(a);

        debug_assert!(ty.is_int(), "expected integer operands");
        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        debug_assert_eq!(
            self.function.value_type(carry),
            Type::Bool,
            "expected boolean carry"
        );

        self.emit(opcode, ty, [a, b, carry], 0)
    }

    pub fn ternary_flags(
        &mut self,
        opcode: Opcode,
        a: Value,
        b: Value,
        carry: Value,
    ) -> (Value, Value) {
        if self.optimizations.fold_flags
            && let Some(carry) = self.const_value(carry)
            && (opcode == Opcode::Iadc && carry == 0 || opcode == Opcode::Isbc && carry != 0)
        {
            let binary = if opcode == Opcode::Iadc {
                Opcode::Iadd
            } else {
                Opcode::Isub
            };
            return self.binary_flags(binary, a, b);
        }

        let producer = self.ternary(opcode, a, b, carry);
        let flags = Value::Flags(producer.into());
        let result = if self.optimizations.fold_flags {
            self.constant_flags(flags)
                .map(|(result, ..)| self.iconst(self.function.value_type(a), result))
                .unwrap_or(producer)
        } else {
            producer
        };

        (result, flags)
    }

    fn fold(&mut self, opcode: Opcode, ty: Type, a: Value, b: Value) -> Option<Value> {
        let right = self.const_value(b)?;
        let left = *self.function.instruction(a);

        match opcode {
            Opcode::Udiv | Opcode::Imul if right.is_power_of_two() => {
                let shift = if opcode == Opcode::Udiv {
                    Opcode::Lshr
                } else {
                    Opcode::Shl
                };

                let count = self.iconst(ty, u64::from(right.trailing_zeros()));

                Some(self.binary(shift, a, count))
            }
            Opcode::Sdiv if right.is_power_of_two() && right < (1u64 << (ty.bits() - 1)) => {
                let shift = right.trailing_zeros();
                let sign_bit = self.iconst(ty, u64::from(ty.bits() - 1));
                let high = self.iconst(ty, u64::from(ty.bits() - shift));
                let count = self.iconst(ty, u64::from(shift));
                let sign = self.ashr(a, sign_bit);
                let bias = self.lshr(sign, high);
                let adjusted = self.iadd(a, bias);

                Some(self.ashr(adjusted, count))
            }
            Opcode::Iadd | Opcode::Isub if self.optimizations.reassociate => {
                if !matches!(left.opcode, Opcode::Iadd | Opcode::Isub) {
                    return None;
                }

                let previous = self.const_value(left.args[1])?;

                let previous = if left.opcode == Opcode::Isub {
                    previous.wrapping_neg()
                } else {
                    previous
                };

                let right = if opcode == Opcode::Isub {
                    right.wrapping_neg()
                } else {
                    right
                };

                let sum = self.iconst(ty, previous.wrapping_add(right));

                Some(self.binary(Opcode::Iadd, left.args[0], sum))
            }
            Opcode::Band if self.optimizations.fold_mask => {
                let mask = ty.mask();
                let bits = ty.bits();

                if left.opcode == Opcode::Rotr
                    && let Some(amount) = self.const_value(left.args[1])
                {
                    let amount = (amount % u64::from(bits)) as u32;
                    let unwrapped = mask >> amount;
                    let wrapped_only = right & unwrapped == 0;

                    if amount != 0 && (wrapped_only || right & !unwrapped & mask == 0) {
                        let (opcode, amount) = if wrapped_only {
                            (Opcode::Shl, bits - amount)
                        } else {
                            (Opcode::Lshr, amount)
                        };

                        let amount = self.iconst(ty, u64::from(amount));
                        let shifted = self.binary(opcode, left.args[0], amount);

                        return Some(self.binary(Opcode::Band, shifted, b));
                    }
                }

                if (right | self.known_zero(&left, ty)) & mask == mask {
                    return Some(a);
                }

                if left.opcode == Opcode::Band
                    && let Some(inner) = self.const_value(left.args[1])
                {
                    if inner & right == inner {
                        return Some(a);
                    }

                    let mask = self.iconst(ty, inner & right);

                    return Some(self.binary(Opcode::Band, left.args[0], mask));
                }

                let low_bits = right & right.wrapping_add(1) == 0;
                let offset = matches!(left.opcode, Opcode::Iadd | Opcode::Isub)
                    && self.const_value(left.args[1]).is_some();

                if !low_bits || !offset {
                    return None;
                }

                let input = *self.function.instruction(left.args[0]);
                let covered = input.opcode == Opcode::Band
                    && self
                        .const_value(input.args[1])
                        .is_some_and(|inner| inner & right == right);

                if !covered {
                    return None;
                }

                let value = self.binary(left.opcode, input.args[0], left.args[1]);

                Some(self.binary(Opcode::Band, value, b))
            }
            _ => None,
        }
    }

    fn known_zero(&self, instruction: &Instruction, ty: Type) -> u64 {
        if !matches!(
            instruction.opcode,
            Opcode::Shl | Opcode::Lshr | Opcode::Band
        ) {
            return 0;
        }

        let Some(constant) = self.const_value(instruction.args[1]) else {
            return 0;
        };

        let mask = ty.mask();
        let amount = (constant % u64::from(ty.bits())) as u32;

        match instruction.opcode {
            Opcode::Shl => (1u64 << amount) - 1,
            Opcode::Lshr => mask & !(mask >> amount),
            _ => !constant & mask,
        }
    }

    pub fn iadd(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Iadd, a, b)
    }

    pub fn isub(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Isub, a, b)
    }

    pub fn imul(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Imul, a, b)
    }

    pub fn iadc(&mut self, a: Value, b: Value, carry: Value) -> Value {
        self.ternary(Opcode::Iadc, a, b, carry)
    }

    pub fn isbc(&mut self, a: Value, b: Value, carry: Value) -> Value {
        self.ternary(Opcode::Isbc, a, b, carry)
    }

    pub fn band(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Band, a, b)
    }

    pub fn bor(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Bor, a, b)
    }

    pub fn bxor(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Bxor, a, b)
    }

    pub fn shl(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Shl, a, b)
    }

    pub fn lshr(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Lshr, a, b)
    }

    pub fn ashr(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Ashr, a, b)
    }

    pub fn rotr(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Rotr, a, b)
    }

    pub fn bnot(&mut self, a: Value) -> Value {
        let ty = self.function.value_type(a);

        debug_assert!(ty.is_int_or_bool(), "expected integer or boolean type");

        if let Some(value) = self.const_value(a) {
            return self.iconst(ty, !value);
        }

        self.emit(Opcode::Bnot, ty, [a, Value::NONE, Value::NONE], 0)
    }

    fn convert(&mut self, opcode: Opcode, ty: Type, a: Value) -> Value {
        let from = self.function.value_type(a);

        let (narrow, wide) = if opcode == Opcode::Trunc {
            (ty, from)
        } else {
            (from, ty)
        };

        debug_assert!(narrow.is_int() && wide.is_int(), "expected integer types");
        debug_assert!(narrow.bits() < wide.bits(), "{opcode} width mismatch");

        if let Some(value) = self.const_value(a) {
            let value = if opcode == Opcode::Sext {
                sign_extend(value, from.bits()) as u64
            } else {
                value
            };

            return self.iconst(ty, value);
        }

        self.emit(opcode, ty, [a, Value::NONE, Value::NONE], 0)
    }

    pub fn zext(&mut self, ty: Type, a: Value) -> Value {
        self.convert(Opcode::Zext, ty, a)
    }

    pub fn sext(&mut self, ty: Type, a: Value) -> Value {
        self.convert(Opcode::Sext, ty, a)
    }

    pub fn trunc(&mut self, ty: Type, a: Value) -> Value {
        self.convert(Opcode::Trunc, ty, a)
    }

    pub fn clz(&mut self, a: Value) -> Value {
        let ty = self.function.value_type(a);

        debug_assert!(ty.is_int(), "expected integer type");

        if let Some(value) = self.const_value(a) {
            return self.iconst(
                ty,
                u64::from(value.leading_zeros() - (u64::BITS - ty.bits())),
            );
        }

        self.emit(Opcode::Clz, ty, [a, Value::NONE, Value::NONE], 0)
    }

    pub fn icmp(&mut self, condition: Condition, a: Value, b: Value) -> Value {
        let ty = self.function.value_type(a);

        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        debug_assert!(ty.is_int_or_bool(), "expected integer or boolean type");

        if let (Some(x), Some(y)) = (self.const_value(a), self.const_value(b)) {
            return self.bconst(condition.eval(x, y, ty.bits()));
        }

        if a == b {
            return self.bconst(condition.eval(0, 0, ty.bits()));
        }

        if ty == Type::Bool && matches!(condition, Condition::Eq | Condition::Ne) {
            if let Some(right) = self.const_value(b) {
                return if (right != 0) == (condition == Condition::Eq) {
                    a
                } else {
                    self.not(a)
                };
            }
            if self.optimizations.packed_bits
                && let Some(value) = self.combine_predicates(Opcode::Bxor, a, b)
            {
                return if condition == Condition::Eq {
                    self.not(value)
                } else {
                    value
                };
            }
        }

        if self.optimizations.packed_bits
            && matches!(condition, Condition::Eq | Condition::Ne)
            && let Some(value) = self.masked_comparison(a, b)
        {
            return if condition == Condition::Eq {
                value
            } else {
                self.not(value)
            };
        }

        self.emit(
            Opcode::Icmp,
            Type::Bool,
            [a, b, Value::NONE],
            condition as u32,
        )
    }

    pub fn test_flags(&mut self, flags: Value, condition: FlagCondition) -> Value {
        debug_assert_eq!(
            self.function.value_type(flags),
            Type::Flags,
            "expected flags"
        );
        debug_assert!(
            self.function.instruction(flags).opcode.supports_flags(),
            "unsupported flag producer"
        );

        let value = if self.optimizations.fold_flags {
            self.fold_flag_test(flags, condition)
        } else {
            None
        }
        .unwrap_or_else(|| {
            self.emit(
                Opcode::TestFlags,
                Type::Bool,
                [flags, Value::NONE, Value::NONE],
                condition as u32,
            )
        });

        if self.const_value(value).is_none() {
            self.flag_predicates.insert(value, (flags, condition));
        }

        value
    }

    pub fn select(&mut self, condition: Value, a: Value, b: Value) -> Value {
        debug_assert_eq!(
            self.function.value_type(condition),
            Type::Bool,
            "expected boolean condition"
        );

        let ty = self.function.value_type(a);

        debug_assert_ne!(ty, Type::Void, "expected a value");
        debug_assert_eq!(ty, self.function.value_type(b), "operand type mismatch");

        match self.const_value(condition) {
            Some(value) => return if value != 0 { a } else { b },
            None if a == b => return a,
            None => {}
        }

        self.emit(
            Opcode::Select,
            ty,
            [a, b, Value::NONE],
            InstructionId::from(condition).0,
        )
    }

    fn mask_address(&mut self, address: Value) -> Value {
        let Some(memory) = self.memory else {
            return address;
        };

        let ty = self.function.value_type(address);

        if u32::from(memory.address_bits) >= ty.bits() {
            return address;
        }

        if let Some(&masked) = self.masks.get(address.index())
            && !masked.is_none()
        {
            return masked;
        }

        if self.fits(address, u32::from(memory.address_bits), FITS_DEPTH) {
            return address;
        }

        let mask = self.iconst(ty, memory.address_mask());
        let masked = self.band(address, mask);

        if self.masks.len() <= address.index() {
            self.masks.resize(address.index() + 1, Value::NONE);
        }

        self.masks[address.index()] = masked;

        masked
    }

    pub fn enable_ram_forwarding(&mut self) {
        if self.optimizations.forward_stores && self.ram.is_none() {
            self.ram = Some(Box::default());
        }
    }

    fn forget_accesses(&mut self) {
        self.cached = None;

        if let Some(entries) = &mut self.ram {
            entries.fill(None);
        }
    }

    fn remember_access(&mut self, access: CachedAccess) {
        if let Some(entries) = &mut self.ram {
            entries.rotate_right(1);
            entries[0] = Some(access);
        }

        self.cached = Some(access);
    }

    pub fn load(&mut self, ty: Type, size: u32, address: Value) -> Value {
        assert!(
            self.function.value_type(address).is_int(),
            "expected integer address"
        );
        assert!(ty.is_int(), "expected integer load type");
        assert!(ty.is_valid_access_size(size), "invalid load size");

        let address = self.mask_address(address);

        let matches = |cached: &CachedAccess| {
            cached.address == address
                && cached.size == size
                && self.function.value_type(cached.value) == ty
        };
        let cached = self.cached.filter(matches).or_else(|| {
            let entries = self.ram.as_ref()?;
            entries.iter().flatten().copied().find(matches)
        });

        if let Some(cached) = cached {
            if size * 8 < ty.bits() && !self.fits(cached.value, size * 8, FITS_DEPTH) {
                let mask = self.iconst(ty, (1u64 << (size * 8)) - 1);

                return self.band(cached.value, mask);
            }

            return cached.value;
        }

        self.flush_memory();

        let value = self.emit(Opcode::Load, ty, [address, Value::NONE, Value::NONE], size);

        if self.optimizations.forward_stores {
            self.remember_access(CachedAccess {
                address,
                size,
                value,
                dirty: false,
            });
        }

        value
    }

    pub fn store(&mut self, size: u32, address: Value, value: Value) {
        let ty = self.function.value_type(value);

        assert!(
            self.function.value_type(address).is_int(),
            "expected integer address"
        );
        assert!(ty.is_int(), "expected integer store type");
        assert!(ty.is_valid_access_size(size), "invalid store size");

        let address = self.mask_address(address);

        if !self.optimizations.forward_stores {
            self.emit(
                Opcode::Store,
                Type::Void,
                [address, value, Value::NONE],
                size,
            );
            return;
        }

        match self.cached {
            Some(cached) if cached.address == address && cached.size == size => {}
            _ => self.flush_memory(),
        }

        if let Some(entries) = &mut self.ram {
            let function = &self.function;
            let constant = function.const_value(address);

            for entry in entries.iter_mut() {
                let Some(old) = entry else { continue };
                let prior = function.const_value(old.address);

                if let (Some(a), Some(b)) = (constant, prior)
                    && (a.checked_add(u64::from(size)).is_some_and(|end| end <= b)
                        || b.checked_add(u64::from(old.size))
                            .is_some_and(|end| end <= a))
                {
                    continue;
                }

                *entry = None;
            }
        }

        self.remember_access(CachedAccess {
            address,
            size,
            value,
            dirty: true,
        });
    }

    pub fn load_host(&mut self, ty: Type, size: u32, address: Value) -> Value {
        assert_eq!(
            self.function.value_type(address),
            Type::I64,
            "expected host pointer"
        );
        assert!(ty.is_valid_host_access(size), "invalid host load width");
        self.flush_memory();
        self.forget_accesses();
        self.emit(
            Opcode::LoadHost,
            ty,
            [address, Value::NONE, Value::NONE],
            size,
        )
    }

    pub fn store_host(&mut self, size: u32, address: Value, value: Value) {
        let ty = self.function.value_type(value);
        assert_eq!(
            self.function.value_type(address),
            Type::I64,
            "expected host pointer"
        );
        assert!(ty.is_valid_host_access(size), "invalid host store width");
        self.flush_memory();
        self.forget_accesses();
        self.emit(
            Opcode::StoreHost,
            Type::Void,
            [address, value, Value::NONE],
            size,
        );
    }

    pub fn call(&mut self, function: HostFunctionId, arguments: &[Value]) -> Option<Value> {
        self.emit_call(function, arguments, None)
    }

    pub fn call_if(
        &mut self,
        condition: Value,
        function: HostFunctionId,
        arguments: &[Value],
    ) -> Option<Value> {
        debug_assert_eq!(
            self.function.value_type(condition),
            Type::Bool,
            "expected boolean condition"
        );

        let return_type = self
            .host
            .get(function)
            .expect("invalid host function")
            .return_type;

        if self.const_value(condition) == Some(0) {
            return (return_type != Type::Void).then(|| self.iconst(return_type, 0));
        }

        self.emit_call(function, arguments, Some(condition))
    }

    pub fn state_address(&mut self) -> Value {
        self.emit(Opcode::StateAddress, Type::I64, [Value::NONE; 3], 0)
    }

    fn emit_call(
        &mut self,
        function: HostFunctionId,
        arguments: &[Value],
        condition: Option<Value>,
    ) -> Option<Value> {
        let host_function = self.host.get(function).expect("invalid host function");

        assert_eq!(
            arguments.len(),
            host_function.parameters.len(),
            "call argument count mismatch"
        );

        for (&argument, &ty) in arguments.iter().zip(&host_function.parameters) {
            assert_eq!(
                self.function.value_type(argument),
                ty,
                "call argument type mismatch"
            );
        }

        let return_type = host_function.return_type;
        let effects = host_function.effects;
        let reads = if effects.may_exit {
            SlotSet::all()
        } else {
            effects.reads
        };

        self.flush_memory();
        self.forget_accesses();
        self.write_slots(self.dirty.intersection(effects.writes));

        match condition {
            Some(condition) => self.write_slots_if(condition, self.dirty.intersection(reads)),
            None => self.write_slots(self.dirty.intersection(reads)),
        }

        let index = u32::try_from(self.function.calls.len()).expect("too many calls");
        let start =
            u32::try_from(self.function.call_arguments.len()).expect("too many call arguments");

        self.function.call_arguments.extend_from_slice(arguments);

        let end =
            u32::try_from(self.function.call_arguments.len()).expect("too many call arguments");

        self.function.calls.push(Call {
            function,
            arguments: start..end,
        });

        let value = self.emit(
            if condition.is_some() {
                Opcode::CallIf
            } else {
                Opcode::Call
            },
            return_type,
            [condition.unwrap_or(Value::NONE), Value::NONE, Value::NONE],
            index,
        );

        for (index, cached) in self.cache.iter_mut().enumerate() {
            if effects.writes.contains(Slot(index as u16)) {
                *cached = None;
            }
        }

        self.assumed = self.assumed.difference(effects.writes);

        (return_type != Type::Void).then_some(value)
    }

    pub fn exit_if(&mut self, condition: Value) {
        debug_assert_eq!(
            self.function.value_type(condition),
            Type::Bool,
            "expected boolean condition"
        );

        if self.const_value(condition) == Some(0) {
            return;
        }

        self.flush_memory();
        self.write_slots_if(condition, self.dirty);
        self.emit(
            Opcode::ExitIf,
            Type::Void,
            [condition, Value::NONE, Value::NONE],
            0,
        );
    }

    pub fn exit(&mut self) {
        self.write_back(false);
        self.emit(Opcode::Exit, Type::Void, [Value::NONE; 3], 0);
    }

    pub fn jump(&mut self, target: impl Location) {
        self.write_back(true);

        let index = self.function.push_target(target.key());
        self.emit(Opcode::Jump, Type::Void, [Value::NONE; 3], index);
    }

    pub fn jump_if(&mut self, condition: Value, target: impl Location) {
        debug_assert_eq!(
            self.function.value_type(condition),
            Type::Bool,
            "expected boolean condition"
        );

        if self.const_value(condition) == Some(0) {
            return;
        }

        // Dirty slots are only written on the taken path, the fallthrough
        // keeps them dirty for later instructions.
        self.flush_memory();
        let kept = self.assumed.union(self.transient);
        self.write_slots_if(condition, self.dirty.difference(kept));

        let index = self.function.push_target(target.key());
        self.emit(
            Opcode::JumpIf,
            Type::Void,
            [condition, Value::NONE, Value::NONE],
            index,
        );
    }

    pub fn branch(&mut self, condition: Value, taken: impl Location, fallthrough: impl Location) {
        self.jump_if(condition, taken);
        self.jump(fallthrough);
    }

    fn jump_dynamic(&mut self, opcode: Opcode, target: Value) {
        let ty = self.function.value_type(target);

        assert!(
            matches!(ty, Type::I32 | Type::I64),
            "expected an integer jump target"
        );

        self.write_back(true);
        self.emit(opcode, Type::Void, [target, Value::NONE, Value::NONE], 0);
    }

    pub fn jump_indirect(&mut self, target: Value) {
        self.jump_dynamic(Opcode::JumpIndirect, target);
    }

    pub fn jump_return(&mut self, target: Value) {
        self.jump_dynamic(Opcode::JumpReturn, target);
    }

    pub fn push_return(&mut self, target: impl Location) {
        let index = self.function.push_target(target.key());
        self.emit(Opcode::PushReturn, Type::Void, [Value::NONE; 3], index);
    }
}
