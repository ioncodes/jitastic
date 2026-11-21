use super::*;

impl FunctionBuilder {
    pub(super) fn emit(&mut self, opcode: Opcode, ty: Type, args: [Value; 3], imm: u32) -> Value {
        let eligible = (opcode.is_binary() && !matches!(opcode, Opcode::Udiv | Opcode::Sdiv))
            || opcode.is_float_binary()
            || opcode.is_float_unary()
            || matches!(
                opcode,
                Opcode::Bitcast
                    | Opcode::Bnot
                    | Opcode::Bswap
                    | Opcode::Zext
                    | Opcode::Sext
                    | Opcode::SextInReg
                    | Opcode::Trunc
                    | Opcode::Clz
                    | Opcode::Icmp
                    | Opcode::Select
                    | Opcode::Iadc
                    | Opcode::Isbc
                    | Opcode::TestFlags
                    | Opcode::StateAddress
                    | Opcode::Fcmp
                    | Opcode::Shuffle
                    | Opcode::ExtractLane
            );
        let key = (opcode, ty, args, imm);

        if self.optimizations.common_subexpressions
            && eligible
            && let Some(&value) = self.expressions.get(&key)
        {
            return value;
        }

        let value = self.function.push(opcode, ty, args, imm);

        if self.optimizations.common_subexpressions && eligible {
            self.expressions.insert(key, value);
        }

        value
    }

    pub fn sign_extend_inreg(&mut self, value: Value, source_bits: u32) -> Value {
        let ty = self.function.value_type(value);
        assert!(
            matches!(ty, Type::I32 | Type::I64),
            "unsupported sign extension type"
        );
        assert!(
            matches!(source_bits, 8 | 16 | 32) && source_bits <= ty.bits(),
            "invalid sign extension width"
        );

        if source_bits == ty.bits() {
            return value;
        }

        if let Some(value) = self.const_value(value) {
            return self.iconst(ty, sign_extend(value, source_bits) as u64);
        }

        self.emit(
            Opcode::SextInReg,
            ty,
            [value, Value::NONE, Value::NONE],
            source_bits,
        )
    }

    pub fn align_down(&mut self, value: Value, alignment: u64) -> Value {
        let ty = self.function.value_type(value);
        assert!(
            ty.is_int() && alignment.is_power_of_two(),
            "invalid alignment"
        );
        assert!(
            alignment - 1 <= ty.mask(),
            "alignment exceeds operand width"
        );
        let mask = self.iconst(ty, !(alignment - 1));
        self.band(value, mask)
    }

    pub fn not(&mut self, predicate: Value) -> Value {
        debug_assert_eq!(
            self.function.value_type(predicate),
            Type::Bool,
            "expected predicate"
        );

        if let Some(value) = self.const_value(predicate) {
            return self.bconst(value == 0);
        }

        if let Some(&(flags, condition)) = self.flag_predicates.get(&predicate) {
            return self.test_flags(flags, condition.inverted());
        }

        let instruction = *self.function.instruction(predicate);

        if instruction.opcode == Opcode::Icmp {
            let condition = Condition::try_from(instruction.imm).unwrap().inverted();
            return self.icmp(condition, instruction.args[0], instruction.args[1]);
        }

        let one = self.bconst(true);

        if instruction.opcode == Opcode::Bxor && instruction.args[1] == one {
            return instruction.args[0];
        }

        self.emit(Opcode::Bxor, Type::Bool, [predicate, one, Value::NONE], 0)
    }

    pub fn test_bits(&mut self, value: Value, mask: u64) -> Value {
        let ty = self.function.value_type(value);
        debug_assert!(ty.is_int(), "expected integer bits");
        let mask = mask & ty.mask();

        if self.optimizations.packed_bits {
            let mut bits = mask;
            let mut predicates = Vec::new();

            while bits != 0 {
                let bit = bits.trailing_zeros();

                if let Some(predicate) = self.bit_predicate(value, bit) {
                    predicates.push(predicate);
                } else {
                    break;
                }

                bits &= bits - 1;
            }

            if bits == 0 {
                let mut result = self.bconst(false);

                for predicate in predicates {
                    result = self.bor(result, predicate);
                }

                return result;
            }
        }

        let mask = self.iconst(ty, mask);
        let bits = self.band(value, mask);
        let zero = self.iconst(ty, 0);
        self.icmp(Condition::Ne, bits, zero)
    }

    pub fn insert_bits(&mut self, base: Value, positioned_value: Value, mask: u64) -> Value {
        let ty = self.function.value_type(base);
        debug_assert!(ty.is_int(), "expected integer bits");
        debug_assert_eq!(
            ty,
            self.function.value_type(positioned_value),
            "bit insertion type mismatch"
        );
        let mask = mask & ty.mask();

        if mask == 0 {
            return base;
        }

        let (base, mut pieces) = if self.optimizations.packed_bits {
            self.insertions
                .get(&base)
                .cloned()
                .unwrap_or((base, Vec::new()))
        } else {
            (base, Vec::new())
        };

        for (previous, _) in &mut pieces {
            *previous &= !mask;
        }

        pieces.retain(|&(mask, _)| mask != 0);
        pieces.push((mask, positioned_value));
        let written = pieces.iter().fold(0, |mask, &(part, _)| mask | part);
        let keep = self.iconst(ty, !written);
        let mut result = self.band(base, keep);

        for &(mask, value) in &pieces {
            let mask = self.iconst(ty, mask);
            let value = self.band(value, mask);
            result = self.bor(result, value);
        }

        if self.optimizations.packed_bits {
            self.insertions.insert(result, (base, pieces));
        }

        result
    }

    pub fn define_bit_predicate(&mut self, value: Value, bit: u32, predicate: Value) {
        if self.optimizations.packed_bits {
            self.bit_predicates.insert((value, bit), Some(predicate));
        }
    }

    fn bit_predicate(&mut self, value: Value, bit: u32) -> Option<Value> {
        if let Some(&known) = self.bit_predicates.get(&(value, bit)) {
            return known;
        }

        let instruction = *self.function.instruction(value);
        let [a, b, _] = instruction.args;
        let width = self.function.value_type(value).bits();
        let result = if let Some(value) = self.const_value(value) {
            Some(self.bconst(value & (1u64 << bit) != 0))
        } else {
            match instruction.opcode {
                Opcode::Band | Opcode::Bor | Opcode::Bxor => {
                    let left = self.bit_predicate(a, bit);
                    let right = self.bit_predicate(b, bit);

                    match (left, right) {
                        (Some(a), Some(b)) => Some(self.binary(instruction.opcode, a, b)),
                        (Some(known), _) | (_, Some(known)) => {
                            match (instruction.opcode, self.const_value(known)) {
                                (Opcode::Band, Some(0)) | (Opcode::Bor, Some(1)) => Some(known),
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                }
                Opcode::Shl | Opcode::Lshr | Opcode::Ashr | Opcode::Rotr => {
                    self.const_value(b).and_then(|amount| {
                        let amount = (amount % u64::from(width)) as u32;
                        let source = match instruction.opcode {
                            Opcode::Shl => bit.checked_sub(amount),
                            Opcode::Lshr => (bit + amount < width).then_some(bit + amount),
                            Opcode::Ashr => Some((bit + amount).min(width - 1)),
                            _ => Some((bit + amount) % width),
                        };

                        match source {
                            Some(source) => self.bit_predicate(a, source),
                            None => Some(self.bconst(false)),
                        }
                    })
                }
                Opcode::Select => {
                    let left = self.bit_predicate(a, bit);
                    let right = self.bit_predicate(b, bit);

                    match (left, right) {
                        (Some(left), Some(right)) => {
                            let condition = instruction.select_cond();

                            match (self.const_value(left), self.const_value(right)) {
                                (Some(1), Some(0)) => Some(condition),
                                (Some(0), Some(1)) => Some(self.not(condition)),
                                _ if left == right => Some(left),
                                _ => Some(self.select(condition, left, right)),
                            }
                        }
                        _ => None,
                    }
                }
                Opcode::Bnot => self
                    .bit_predicate(a, bit)
                    .map(|predicate| self.not(predicate)),
                Opcode::Trunc | Opcode::Zext | Opcode::Sext | Opcode::SextInReg => {
                    let source_width = if instruction.opcode == Opcode::SextInReg {
                        instruction.imm
                    } else {
                        self.function.value_type(a).bits()
                    };

                    if bit < source_width {
                        self.bit_predicate(a, bit)
                    } else if instruction.opcode == Opcode::Zext {
                        Some(self.bconst(false))
                    } else {
                        self.bit_predicate(a, source_width - 1)
                    }
                }
                _ => None,
            }
        };
        self.bit_predicates.insert((value, bit), result);
        result
    }

    pub(super) fn masked_comparison(&mut self, left: Value, right: Value) -> Option<Value> {
        let expected = self.const_value(right)?;
        let instruction = *self.function.instruction(left);

        if instruction.opcode != Opcode::Band {
            return None;
        }

        let mask = self.const_value(instruction.args[1])?;

        if expected & !mask != 0 {
            return Some(self.bconst(false));
        }

        let mut bits = mask;
        let mut predicates = Vec::new();

        while bits != 0 {
            let bit = bits.trailing_zeros();
            let predicate = self.bit_predicate(instruction.args[0], bit)?;
            predicates.push((predicate, expected & (1u64 << bit) != 0));
            bits &= bits - 1;
        }

        let mut result = self.bconst(true);

        for (predicate, set) in predicates {
            let predicate = if set { predicate } else { self.not(predicate) };
            result = self.band(result, predicate);
        }

        Some(result)
    }

    pub(super) fn constant_flags(&self, flags: Value) -> Option<(u64, bool, bool, bool, bool)> {
        let instruction = self.function.instruction(flags);
        let [a, b, c] = instruction.args;
        let ty = instruction.ty;
        let left = self.const_value(a)? & ty.mask();
        let right = self.const_value(b)? & ty.mask();
        let carry_in = if matches!(instruction.opcode, Opcode::Iadc | Opcode::Isbc) {
            self.const_value(c)? != 0
        } else {
            instruction.opcode == Opcode::Isub
        };
        let (result, carry, signed) = match instruction.opcode {
            Opcode::Iadd | Opcode::Iadc => {
                let sum = u128::from(left) + u128::from(right) + u128::from(carry_in);
                let signed = i128::from(sign_extend(left, ty.bits()))
                    + i128::from(sign_extend(right, ty.bits()))
                    + i128::from(carry_in);
                (
                    sum as u64 & ty.mask(),
                    sum > u128::from(ty.mask()),
                    Some(signed),
                )
            }
            Opcode::Isub | Opcode::Isbc => {
                let subtrahend = u128::from(right) + u128::from(!carry_in);
                let result =
                    left.wrapping_sub(right).wrapping_sub(u64::from(!carry_in)) & ty.mask();
                let signed = i128::from(sign_extend(left, ty.bits()))
                    - i128::from(sign_extend(right, ty.bits()))
                    - i128::from(!carry_in);
                (result, u128::from(left) >= subtrahend, Some(signed))
            }
            Opcode::Band | Opcode::Bor | Opcode::Bxor => (
                instruction.opcode.eval(left, right, ty.bits())? & ty.mask(),
                false,
                None,
            ),
            _ => return None,
        };

        let bound = 1i128 << (ty.bits() - 1);
        let overflow = signed.is_some_and(|value| value < -bound || value >= bound);
        Some((
            result,
            result & (1u64 << (ty.bits() - 1)) != 0,
            result == 0,
            carry,
            overflow,
        ))
    }

    pub(super) fn fold_flag_test(
        &mut self,
        flags: Value,
        condition: FlagCondition,
    ) -> Option<Value> {
        if let Some((_, negative, zero, carry, overflow)) = self.constant_flags(flags) {
            return Some(self.bconst(condition.eval(negative, zero, carry, overflow)));
        }

        let instruction = *self.function.instruction(flags);
        let [a, b, _] = instruction.args;

        if instruction.opcode == Opcode::Isub {
            let comparison = match condition {
                FlagCondition::Zero => Some(Condition::Eq),
                FlagCondition::NotZero => Some(Condition::Ne),
                FlagCondition::Carry => Some(Condition::Uge),
                FlagCondition::NotCarry => Some(Condition::Ult),
                FlagCondition::Less => Some(Condition::Slt),
                FlagCondition::GreaterEqual => Some(Condition::Sge),
                FlagCondition::LessEqual => Some(Condition::Sle),
                FlagCondition::Greater => Some(Condition::Sgt),
                _ => None,
            };

            if let Some(comparison) = comparison {
                return Some(self.icmp(comparison, a, b));
            }
        }

        let zero_operand = self.const_value(b) == Some(0)
            && matches!(instruction.opcode, Opcode::Iadd | Opcode::Isub);

        if zero_operand || instruction.opcode.is_bitwise() {
            let carry = instruction.opcode == Opcode::Isub;

            match condition {
                FlagCondition::Carry => return Some(self.bconst(carry)),
                FlagCondition::NotCarry => return Some(self.bconst(!carry)),
                FlagCondition::Overflow => return Some(self.bconst(false)),
                FlagCondition::NotOverflow => return Some(self.bconst(true)),
                _ => {}
            }

            let result = if zero_operand {
                a
            } else {
                Value::Result(flags.into())
            };
            let zero = self.iconst(instruction.ty, 0);
            let comparison = match condition {
                FlagCondition::Zero => Condition::Eq,
                FlagCondition::NotZero => Condition::Ne,
                FlagCondition::Negative | FlagCondition::Less => Condition::Slt,
                FlagCondition::NotNegative | FlagCondition::GreaterEqual => Condition::Sge,
                FlagCondition::LessEqual => Condition::Sle,
                FlagCondition::Greater => Condition::Sgt,
                _ => unreachable!(),
            };
            return Some(self.icmp(comparison, result, zero));
        }

        None
    }

    pub(super) fn combine_predicates(
        &mut self,
        opcode: Opcode,
        a: Value,
        b: Value,
    ) -> Option<Value> {
        use FlagCondition as F;
        let &(left, ca) = self.flag_predicates.get(&a)?;
        let &(right, cb) = self.flag_predicates.get(&b)?;

        if left != right {
            return None;
        }

        for (ca, cb) in [(ca, cb), (cb, ca)] {
            let combined = match (opcode, ca, cb) {
                (Opcode::Bxor, F::Negative, F::Overflow) => Some(F::Less),
                (Opcode::Bxor, F::NotNegative, F::Overflow)
                | (Opcode::Bxor, F::Negative, F::NotOverflow) => Some(F::GreaterEqual),
                (Opcode::Band, F::GreaterEqual, F::NotZero) => Some(F::Greater),
                (Opcode::Bor, F::Less, F::Zero) => Some(F::LessEqual),
                _ => None,
            };

            if let Some(combined) = combined {
                return Some(self.test_flags(left, combined));
            }

            if opcode == Opcode::Band && ca == F::Carry && cb == F::NotZero {
                let instruction = *self.function.instruction(left);

                if instruction.opcode == Opcode::Isub {
                    return Some(self.icmp(
                        Condition::Ugt,
                        instruction.args[0],
                        instruction.args[1],
                    ));
                }
            }
        }

        None
    }
}
