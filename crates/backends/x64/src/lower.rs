use std::ops::{Deref, DerefMut};

use jit_backend::lower::{LowerState, host_address};
use jit_backend::{
    BinaryOperation, CarryOperation, ConditionKind, ContextSlot, FlagValue, LowerError,
    LowerErrorKind, OperandIndex, PinnedField, Predicate, Source, StateField, StateStore,
    StoreValue,
};
use jit_gir::{
    Condition, Effects, Endian, FlagCondition, Function, Guest, Opcode, Optimizations, SlotSet,
    Type,
};
use jit_mir::{MachineFunction, RegisterClass};
use jit_rt::MemoryAccess;

use crate::Instruction;
use crate::instruction::argument_register;

extern "C" fn multiply_add_single<const SUBTRACT: bool>(left: u32, right: u32, addend: u32) -> u32 {
    let left = f32::from_bits(left);
    let right = f32::from_bits(right);
    let addend = f32::from_bits(addend);
    let addend = if SUBTRACT && !addend.is_nan() {
        -addend
    } else {
        addend
    };
    left.mul_add(right, addend).to_bits()
}

extern "C" fn multiply_add_double<const SUBTRACT: bool>(left: u64, right: u64, addend: u64) -> u64 {
    let left = f64::from_bits(left);
    let right = f64::from_bits(right);
    let addend = f64::from_bits(addend);
    let addend = if SUBTRACT && !addend.is_nan() {
        -addend
    } else {
        addend
    };
    left.mul_add(right, addend).to_bits()
}

pub struct Lowerer {
    state: LowerState<Instruction>,
    movbe: bool,
    fma: bool,
    lzcnt: bool,
}

impl Deref for Lowerer {
    type Target = LowerState<Instruction>;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl DerefMut for Lowerer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}

impl Lowerer {
    pub fn new(
        guest: &Guest,
        access: MemoryAccess,
        memory_effects: Effects,
        optimizations: Optimizations,
        pinned: Vec<PinnedField>,
    ) -> Self {
        #[cfg(target_arch = "x86_64")]
        let (movbe, fma, lzcnt) = (
            std::is_x86_feature_detected!("movbe"),
            std::is_x86_feature_detected!("fma"),
            std::is_x86_feature_detected!("lzcnt"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let (movbe, fma, lzcnt) = (false, false, false);

        Self {
            movbe,
            fma,
            lzcnt,
            state: LowerState::new("x64", guest, access, memory_effects, optimizations, pinned),
        }
    }

    pub fn function(&self) -> &MachineFunction<Instruction> {
        &self.state.function
    }

    pub fn lower(
        &mut self,
        function: &Function,
        guest: &Guest,
    ) -> Result<&mut MachineFunction<Instruction>, LowerError> {
        self.state.prepare(function, guest, |_| None);

        self.lower_inner(function, guest)
            .inspect_err(|_| self.state.function.clear())?;

        Ok(&mut self.state.function)
    }

    fn lower_inner(&mut self, function: &Function, guest: &Guest) -> Result<(), LowerError> {
        self.function.name.clone_from(&function.name);
        self.function.comment.clone_from(&function.comment);

        self.current = function.instructions.len().saturating_sub(1);

        if !function.is_terminated() {
            return Err(self.error(LowerErrorKind::Unterminated));
        }

        for (index, instruction) in function.instructions.iter().enumerate() {
            self.current = index;

            if !self.live[index] {
                continue;
            }

            if !self.stores.is_empty()
                && !instruction.opcode.is_pure()
                && !matches!(
                    instruction.opcode,
                    Opcode::SetStateIf | Opcode::CallIf | Opcode::ExitIf | Opcode::JumpIf
                )
            {
                return Err(self.error(LowerErrorKind::StoreWithoutConsumer));
            }

            let pinned_read = instruction.opcode == Opcode::GetState
                && self
                    .slot_pins
                    .get(instruction.imm as usize)
                    .is_some_and(Option::is_some);
            let deferred =
                matches!(instruction.opcode, Opcode::Iconst | Opcode::Icmp) || pinned_read;

            let result = if instruction.has_result() && !deferred {
                self.bits(instruction.ty)?;
                let class = if instruction.ty.is_float() || instruction.ty.is_vector() {
                    RegisterClass::Float
                } else {
                    RegisterClass::Integer
                };
                Some(self.function.new_register(class))
            } else {
                None
            };

            let [a, b, c] = instruction.args;

            let lowered = match instruction.opcode {
                Opcode::Iconst => {
                    self.bits(instruction.ty)?;

                    if instruction.ty == Type::I64
                        && function.consts.get(instruction.imm as usize).is_none()
                    {
                        return Err(self.error(LowerErrorKind::OutOfRange(OperandIndex::Constant)));
                    }

                    None
                }
                Opcode::GetState | Opcode::SetState => {
                    let Some(slot) = guest.layout.slots.get(instruction.imm as usize) else {
                        return Err(self.error(LowerErrorKind::OutOfRange(OperandIndex::Slot)));
                    };

                    self.bits(slot.ty)?;

                    let bits = slot.size * 8;

                    let offset = i32::try_from(slot.offset)
                        .map_err(|_| self.error(LowerErrorKind::ContextOffset))?;
                    let pinned = self.slot_pins[instruction.imm as usize];

                    if instruction.opcode == Opcode::GetState {
                        if instruction.ty != slot.ty {
                            return Err(
                                self.error(LowerErrorKind::TypeMismatch(instruction.opcode))
                            );
                        }

                        match pinned {
                            Some(_) => None,
                            None => Some(Instruction::LoadContext {
                                destination: result.expect("typed instructions have a result"),
                                bits,
                                offset,
                            }),
                        }
                    } else {
                        if self.value_type(function, a)? != slot.ty {
                            return Err(
                                self.error(LowerErrorKind::TypeMismatch(instruction.opcode))
                            );
                        }

                        let source = self.register(function, a)?;

                        match pinned {
                            Some(field) => {
                                self.materialize_reads(function, field, index);

                                Some(Instruction::WritePinned { source, field })
                            }
                            None => Some(Instruction::StoreContext {
                                source,
                                bits,
                                offset,
                            }),
                        }
                    }
                }
                Opcode::SetStateIf => {
                    let Some(slot) = guest.layout.slots.get(instruction.imm as usize) else {
                        return Err(self.error(LowerErrorKind::OutOfRange(OperandIndex::Slot)));
                    };

                    self.bits(slot.ty)?;

                    if self.value_type(function, a)? != slot.ty {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    if self.store_condition.is_some_and(|condition| condition != b) {
                        return Err(self.error(LowerErrorKind::StoreConditionsDiffer));
                    }

                    let offset = i32::try_from(slot.offset)
                        .map_err(|_| self.error(LowerErrorKind::ContextOffset))?;
                    let field = match self.slot_pins[instruction.imm as usize] {
                        Some(field) => {
                            self.materialize_reads(function, field, index);

                            StateField::Pinned(field)
                        }
                        None => StateField::Context(ContextSlot {
                            offset,
                            bits: slot.size * 8,
                        }),
                    };
                    let value = match function.const_value(a) {
                        Some(constant) => StoreValue::Constant(constant),
                        None => StoreValue::Register(self.register(function, a)?),
                    };

                    self.store_condition = Some(b);
                    self.stores.push(StateStore { field, value });

                    None
                }
                Opcode::Udiv | Opcode::Sdiv => {
                    if !matches!(instruction.ty, Type::I32 | Type::I64)
                        || self.value_type(function, a)? != instruction.ty
                        || self.value_type(function, b)? != instruction.ty
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    Some(Instruction::Divide {
                        destination: result.expect("typed instructions have a result"),
                        dividend: self.register(function, a)?,
                        divisor: self.register(function, b)?,
                        signed: instruction.opcode == Opcode::Sdiv,
                        bits: instruction.ty.bits(),
                    })
                }
                Opcode::Fcmp => {
                    let ty = self.value_type(function, a)?;

                    if instruction.ty != Type::Bool
                        || !ty.is_float()
                        || self.value_type(function, b)? != ty
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    let condition =
                        jit_gir::FloatCondition::try_from(instruction.imm).map_err(|_| {
                            self.error(LowerErrorKind::InvalidCondition(
                                ConditionKind::FloatingPoint,
                            ))
                        })?;
                    Some(Instruction::FloatCompare {
                        condition,
                        destination: result.expect("typed instructions have a result"),
                        left: self.register(function, a)?,
                        right: self.register(function, b)?,
                        bits: self.bits(ty)?,
                    })
                }
                Opcode::Fma | Opcode::Fms => {
                    if !instruction.ty.is_float()
                        || self.value_type(function, a)? != instruction.ty
                        || self.value_type(function, b)? != instruction.ty
                        || self.value_type(function, c)? != instruction.ty
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    if !self.fma {
                        let integer = if instruction.ty == Type::F32 {
                            Type::I32
                        } else {
                            Type::I64
                        };
                        let mut arguments = Vec::with_capacity(3);

                        for value in [a, b, c] {
                            let source = self.register(function, value)?;
                            let destination = self.new_register();
                            self.function.instructions.push(Instruction::FloatUnary {
                                operation: Opcode::Bitcast,
                                destination,
                                source,
                                from: instruction.ty,
                                to: integer,
                            });
                            arguments.push(destination);
                        }

                        let address = match (instruction.ty, instruction.opcode) {
                            (Type::F32, Opcode::Fma) => {
                                multiply_add_single::<false> as *const () as usize
                            }
                            (Type::F32, _) => multiply_add_single::<true> as *const () as usize,
                            (Type::F64, Opcode::Fma) => {
                                multiply_add_double::<false> as *const () as usize
                            }
                            _ => multiply_add_double::<true> as *const () as usize,
                        };
                        let returned = self.new_register();
                        self.function.instructions.push(Instruction::Call {
                            name: "multiply_add",
                            address,
                            arguments,
                            destination: Some(returned),
                            return_bits: integer.bits(),
                        });
                        Some(Instruction::FloatUnary {
                            operation: Opcode::Bitcast,
                            destination: result.expect("typed instructions have a result"),
                            source: returned,
                            from: integer,
                            to: instruction.ty,
                        })
                    } else {
                        Some(Instruction::FloatMultiplyAdd {
                            subtract: instruction.opcode == Opcode::Fms,
                            destination: result.expect("typed instructions have a result"),
                            left: self.register(function, a)?,
                            right: self.register(function, b)?,
                            addend: self.register(function, c)?,
                            bits: instruction.ty.bits(),
                        })
                    }
                }
                Opcode::Bitcast
                | Opcode::Fconvert
                | Opcode::Fsqrt
                | Opcode::FfromSint
                | Opcode::FtoSintSat => {
                    let from = self.value_type(function, a)?;
                    let to = instruction.ty;

                    if !instruction.opcode.converts(from, to) {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    Some(Instruction::FloatUnary {
                        operation: instruction.opcode,
                        destination: result.expect("typed instructions have a result"),
                        source: self.register(function, a)?,
                        from,
                        to,
                    })
                }
                Opcode::Fadd
                | Opcode::Fsub
                | Opcode::Fmul
                | Opcode::Fdiv
                | Opcode::Fmin
                | Opcode::Fmax => {
                    if !(instruction.ty.is_float() || instruction.ty.is_vector())
                        || self.value_type(function, a)? != instruction.ty
                        || self.value_type(function, b)? != instruction.ty
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    Some(Instruction::FloatBinary {
                        operation: instruction.opcode,
                        destination: result.expect("typed instructions have a result"),
                        left: self.register(function, a)?,
                        right: self.register(function, b)?,
                        bits: instruction.ty.bits(),
                    })
                }
                Opcode::Iadd
                | Opcode::Isub
                | Opcode::Imul
                | Opcode::Band
                | Opcode::Bor
                | Opcode::Bxor
                | Opcode::Shl
                | Opcode::Lshr
                | Opcode::Ashr
                | Opcode::Rotr => {
                    let left_type = self.value_type(function, a)?;
                    let right_type = self.value_type(function, b)?;

                    if !left_type.is_int_or_bool()
                        || left_type != instruction.ty
                        || right_type != instruction.ty
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    if instruction.ty == Type::Bool && !instruction.opcode.is_bitwise() {
                        return Err(self.error(LowerErrorKind::BooleanArithmetic));
                    }

                    let operation = match instruction.opcode {
                        Opcode::Iadd => BinaryOperation::Add,
                        Opcode::Isub => BinaryOperation::Subtract,
                        Opcode::Imul => BinaryOperation::Multiply,
                        Opcode::Band => BinaryOperation::And,
                        Opcode::Bor => BinaryOperation::Or,
                        Opcode::Bxor => BinaryOperation::Xor,
                        Opcode::Shl => BinaryOperation::ShiftLeft,
                        Opcode::Lshr => BinaryOperation::ShiftRightLogical,
                        Opcode::Ashr => BinaryOperation::ShiftRightArithmetic,
                        Opcode::Rotr => BinaryOperation::RotateRight,
                        _ => unreachable!(),
                    };

                    let bits = self.bits(instruction.ty)?;

                    let (a, b) = if instruction.opcode.is_commutative()
                        && self.last_use[a.index()] > index
                        && self.last_use[b.index()] == index
                        && function.const_value(b).is_none()
                    {
                        (b, a)
                    } else {
                        (a, b)
                    };

                    let right = if operation.is_shift()
                        && let Some(count) = function.const_value(b)
                    {
                        Source::Immediate((count % u64::from(bits)) as i32)
                    } else {
                        self.source(function, b, bits)?
                    };

                    let destination = result.expect("typed instructions have a result");
                    let left = self.register(function, a)?;
                    let output_flags = self.values[index].flags.map(FlagValue::Saved);
                    let mut selected = Instruction::Binary {
                        operation,
                        bits,
                        destination,
                        output_flags,
                        left,
                        right,
                    };

                    if output_flags.is_none() {
                        match (operation, right) {
                            (BinaryOperation::And, Source::Immediate(mask @ (0xff | 0xffff)))
                                if self.values[a.index()].result.is_none()
                                    && self.function.instruction_comments.is_empty() =>
                            {
                                if let Some(&Instruction::ReadPinned {
                                    destination: read,
                                    field,
                                }) = self.function.instructions.last()
                                    && read == left
                                {
                                    self.function.instructions.pop();
                                    selected = Instruction::ExtendPinned {
                                        destination,
                                        field,
                                        bits: mask.count_ones(),
                                    };
                                }
                            }
                            (
                                BinaryOperation::Add | BinaryOperation::Subtract,
                                Source::Immediate(n),
                            ) if self.last_use[a.index()] > index
                                && self.values[a.index()].result.is_some()
                                && (n != i32::MIN
                                    || bits == 32
                                    || matches!(operation, BinaryOperation::Add)) =>
                            {
                                let displacement = if matches!(operation, BinaryOperation::Subtract)
                                {
                                    n.wrapping_neg()
                                } else {
                                    n
                                };

                                selected = Instruction::Lea {
                                    destination,
                                    base: left,
                                    index: None,
                                    scale: 0,
                                    displacement,
                                    bits,
                                };
                            }
                            (BinaryOperation::Multiply, Source::Immediate(n @ (3 | 5 | 9))) => {
                                selected = Instruction::Lea {
                                    destination,
                                    base: left,
                                    index: Some(left),
                                    scale: (n - 1).trailing_zeros() as u8,
                                    displacement: 0,
                                    bits,
                                };
                            }
                            (BinaryOperation::Add, Source::Register(addend))
                                if a != b && self.optimizations.dead_code =>
                            {
                                if let Some(&Instruction::Binary {
                                    operation: BinaryOperation::ShiftLeft,
                                    destination: shifted,
                                    left: source,
                                    right: Source::Immediate(scale @ 1..=3),
                                    output_flags: None,
                                    ..
                                }) = self.function.instructions.last()
                                    && ((shifted == addend
                                        && b.index() + 1 == index
                                        && self.last_use[b.index()] == index)
                                        || (shifted == left
                                            && a.index() + 1 == index
                                            && self.last_use[a.index()] == index))
                                    && self.function.instruction_comments.is_empty()
                                {
                                    self.function.instructions.pop();
                                    let base = if shifted == addend { left } else { addend };

                                    selected = Instruction::Lea {
                                        destination,
                                        base,
                                        index: Some(source),
                                        scale: scale as u8,
                                        displacement: 0,
                                        bits,
                                    };
                                }
                            }
                            _ => {}
                        }
                    }

                    Some(selected)
                }
                Opcode::Shuffle => {
                    if instruction.ty != Type::F32X4
                        || !matches!(self.value_type(function, a)?, Type::F32 | Type::F32X4)
                        || !matches!(self.value_type(function, b)?, Type::F32 | Type::F32X4)
                    {
                        return Err(self.error(LowerErrorKind::ShuffleLanes));
                    }

                    Some(Instruction::Shuffle {
                        destination: result.expect("typed instructions have a result"),
                        left: self.register(function, a)?,
                        right: self.register(function, b)?,
                        selector: u8::try_from(instruction.imm)
                            .map_err(|_| self.error(LowerErrorKind::ShuffleSelector))?,
                    })
                }
                Opcode::ExtractLane => {
                    if instruction.ty != Type::F32
                        || self.value_type(function, a)? != Type::F32X4
                        || instruction.imm >= 4
                    {
                        return Err(self.error(LowerErrorKind::LaneExtraction));
                    }

                    Some(Instruction::ExtractLane {
                        destination: result.expect("typed instructions have a result"),
                        source: self.register(function, a)?,
                        lane: instruction.imm as u8,
                    })
                }
                Opcode::Bswap => {
                    if !matches!(instruction.ty, Type::I32 | Type::I64)
                        || self.value_type(function, a)? != instruction.ty
                        || !instruction.ty.is_valid_access_size(instruction.imm)
                    {
                        return Err(self.error(LowerErrorKind::ByteSwapWidth));
                    }

                    Some(Instruction::ByteSwap {
                        destination: result.expect("typed instructions have a result"),
                        source: self.register(function, a)?,
                        size: instruction.imm,
                    })
                }
                Opcode::Bnot => {
                    if !instruction.ty.is_int() || self.value_type(function, a)? != instruction.ty {
                        return Err(self.error(LowerErrorKind::IntegerOperand(instruction.opcode)));
                    }

                    let bits = self.bits(instruction.ty)?;

                    Some(Instruction::Binary {
                        operation: BinaryOperation::Xor,
                        bits,
                        destination: result.expect("typed instructions have a result"),
                        output_flags: None,
                        left: self.register(function, a)?,
                        right: Source::Immediate(-1),
                    })
                }
                Opcode::Zext | Opcode::Sext | Opcode::Trunc => {
                    let from = self.value_type(function, a)?;

                    let (narrow, wide) = if instruction.opcode == Opcode::Trunc {
                        (instruction.ty, from)
                    } else {
                        (from, instruction.ty)
                    };

                    if !narrow.is_int() || !wide.is_int() || narrow.bits() >= wide.bits() {
                        return Err(self.error(LowerErrorKind::WidthMismatch(instruction.opcode)));
                    }

                    let destination = result.expect("typed instructions have a result");
                    let source = self.register(function, a)?;
                    let bits = narrow.bits();

                    if instruction.opcode == Opcode::Sext {
                        Some(Instruction::SignExtend {
                            destination,
                            source,
                            bits,
                            destination_bits: instruction.ty.bits(),
                        })
                    } else {
                        Some(Instruction::ZeroExtend {
                            destination,
                            source,
                            bits,
                        })
                    }
                }
                Opcode::SextInReg => {
                    if !matches!(instruction.ty, Type::I32 | Type::I64)
                        || self.value_type(function, a)? != instruction.ty
                        || !matches!(instruction.imm, 8 | 16 | 32)
                        || instruction.imm >= instruction.ty.bits()
                    {
                        return Err(self.error(LowerErrorKind::SignExtension));
                    }

                    Some(Instruction::SignExtend {
                        destination: result.expect("typed instructions have a result"),
                        source: self.register(function, a)?,
                        bits: instruction.imm,
                        destination_bits: instruction.ty.bits(),
                    })
                }
                Opcode::Clz => {
                    if !instruction.ty.is_int() || self.value_type(function, a)? != instruction.ty {
                        return Err(self.error(LowerErrorKind::IntegerOperand(instruction.opcode)));
                    }

                    if !self.lzcnt {
                        return Err(self.error(LowerErrorKind::MissingCpuFeature("lzcnt")));
                    }

                    Some(Instruction::CountLeadingZeros {
                        destination: result.expect("typed instructions have a result"),
                        source: self.register(function, a)?,
                        bits: self.bits(instruction.ty)?,
                    })
                }
                Opcode::Iadc | Opcode::Isbc => {
                    if !instruction.ty.is_int()
                        || self.value_type(function, a)? != instruction.ty
                        || self.value_type(function, b)? != instruction.ty
                        || self.value_type(function, c)? != Type::Bool
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    let operation = match instruction.opcode {
                        Opcode::Iadc => CarryOperation::Add,
                        Opcode::Isbc => CarryOperation::Subtract,
                        _ => unreachable!(),
                    };
                    let bits = self.bits(instruction.ty)?;

                    let (a, b) = if instruction.opcode == Opcode::Iadc
                        && self.last_use[a.index()] > index
                        && self.last_use[b.index()] == index
                        && function.const_value(b).is_none()
                    {
                        (b, a)
                    } else {
                        (a, b)
                    };

                    Some(Instruction::Carry {
                        operation,
                        bits,
                        destination: result.expect("typed instructions have a result"),
                        output_flags: self.values[index].flags.map(FlagValue::Saved),
                        left: self.register(function, a)?,
                        right: self.source(function, b, bits)?,
                        carry: self.register(function, c)?,
                    })
                }
                Opcode::Icmp => {
                    let left_type = self.value_type(function, a)?;
                    let right_type = self.value_type(function, b)?;

                    if !left_type.is_int_or_bool()
                        || instruction.ty != Type::Bool
                        || left_type != right_type
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    self.bits(left_type)?;

                    let condition = Condition::try_from(instruction.imm).map_err(|_| {
                        self.error(LowerErrorKind::InvalidCondition(ConditionKind::Comparison))
                    })?;

                    let signed = matches!(
                        condition,
                        Condition::Slt | Condition::Sle | Condition::Sgt | Condition::Sge
                    );

                    if left_type == Type::Bool && signed {
                        return Err(self.error(LowerErrorKind::SignedBooleanComparison));
                    }

                    None
                }
                Opcode::TestFlags => {
                    if instruction.ty != Type::Bool || self.value_type(function, a)? != Type::Flags
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    let condition = FlagCondition::try_from(instruction.imm).map_err(|_| {
                        self.error(LowerErrorKind::InvalidCondition(ConditionKind::Flag))
                    })?;

                    Some(Instruction::TestFlags {
                        flags: FlagValue::Saved(self.register(function, a)?),
                        condition,
                        destination: result.expect("typed instructions have a result"),
                    })
                }
                Opcode::Select => {
                    if self.value_type(function, a)? != instruction.ty
                        || self.value_type(function, b)? != instruction.ty
                    {
                        return Err(self.error(LowerErrorKind::TypeMismatch(instruction.opcode)));
                    }

                    let condition = self.condition(function, instruction.select_cond())?;
                    let destination = result.expect("typed instructions have a result");
                    let constants = (function.const_value(a), function.const_value(b));

                    match (condition, constants) {
                        (Predicate::Compare(comparison), (Some(1), Some(0)))
                            if instruction.ty.is_int() =>
                        {
                            Some(Instruction::Compare {
                                comparison,
                                destination,
                            })
                        }
                        (Predicate::Compare(mut comparison), (Some(0), Some(1)))
                            if instruction.ty.is_int() =>
                        {
                            comparison.condition = comparison.condition.inverted();

                            Some(Instruction::Compare {
                                comparison,
                                destination,
                            })
                        }
                        (condition, _) => Some(Instruction::Select {
                            bits: self.bits(instruction.ty)?,
                            destination,
                            condition,
                            on_true: self.register(function, a)?,
                            on_false: self.register(function, b)?,
                        }),
                    }
                }
                Opcode::LoadHost | Opcode::StoreHost => {
                    let load = instruction.opcode == Opcode::LoadHost;
                    let ty = if load {
                        instruction.ty
                    } else {
                        self.value_type(function, b)?
                    };

                    if self.value_type(function, a)? != Type::I64
                        || !matches!(
                            ty,
                            Type::I32 | Type::I64 | Type::F32 | Type::F64 | Type::F32X4
                        )
                        || !ty.is_valid_host_access(instruction.imm)
                    {
                        return Err(self.error(LowerErrorKind::HostMemoryAccess));
                    }

                    let (base, offset) = host_address(function, a);
                    let address = self.register(function, base)?;
                    let size = instruction.imm;

                    if load {
                        Some(Instruction::LoadHost {
                            destination: result.expect("typed instructions have a result"),
                            address,
                            offset,
                            size,
                            bits: ty.bits(),
                        })
                    } else {
                        Some(Instruction::StoreHost {
                            address,
                            offset,
                            value: self.register(function, b)?,
                            size,
                        })
                    }
                }
                Opcode::Load | Opcode::Store => {
                    let Some(memory) = guest.memory else {
                        return Err(self.error(LowerErrorKind::MemoryNotConfigured));
                    };

                    if !matches!(self.value_type(function, a)?, Type::I32 | Type::I64) {
                        return Err(self.error(LowerErrorKind::MemoryAddressType));
                    }

                    let ty = if instruction.opcode == Opcode::Load {
                        instruction.ty
                    } else {
                        self.value_type(function, b)?
                    };

                    let bits = self.bits(ty)?;
                    let size = instruction.imm;

                    if !ty.is_valid_access_size(size) {
                        return Err(self.error(LowerErrorKind::MemoryAccessSize));
                    }

                    let swap = memory.endian == Endian::Big && size > 1;
                    let address = self.register(function, a)?;

                    match (instruction.opcode, self.access) {
                        (Opcode::Load, MemoryAccess::Callbacks) => {
                            let load = Instruction::LoadMemory {
                                destination: result.expect("typed instructions have a result"),
                                address,
                                size,
                                bits,
                            };
                            self.state
                                .callback(function, index, load, self.state.memory_effects);

                            None
                        }
                        (Opcode::Load, MemoryAccess::Direct) if swap && self.movbe => {
                            Some(Instruction::LoadBigEndian {
                                destination: result.expect("typed instructions have a result"),
                                address,
                                size,
                            })
                        }
                        (Opcode::Store, MemoryAccess::Direct) if swap && self.movbe => {
                            Some(Instruction::StoreBigEndian {
                                value: self.register(function, b)?,
                                address,
                                size,
                            })
                        }
                        (Opcode::Load, MemoryAccess::Direct | MemoryAccess::Fastmem) if swap => {
                            let loaded = self.new_register();

                            self.function.instructions.push(Instruction::LoadDirect {
                                destination: loaded,
                                address,
                                size,
                                bits,
                            });

                            Some(Instruction::ByteSwap {
                                destination: result.expect("typed instructions have a result"),
                                source: loaded,
                                size,
                            })
                        }
                        (Opcode::Load, MemoryAccess::Direct | MemoryAccess::Fastmem) => {
                            Some(Instruction::LoadDirect {
                                destination: result.expect("typed instructions have a result"),
                                address,
                                size,
                                bits,
                            })
                        }
                        (_, MemoryAccess::Callbacks) => {
                            let store = Instruction::StoreMemory {
                                address,
                                value: self.register(function, b)?,
                                size,
                            };
                            self.state
                                .callback(function, index, store, self.state.memory_effects);

                            None
                        }
                        (_, MemoryAccess::Direct | MemoryAccess::Fastmem) => {
                            let mut value = self.register(function, b)?;

                            if swap {
                                let swapped = self.new_register();

                                self.function.instructions.push(Instruction::ByteSwap {
                                    destination: swapped,
                                    source: value,
                                    size,
                                });

                                value = swapped;
                            }

                            Some(Instruction::StoreDirect {
                                address,
                                value,
                                size,
                            })
                        }
                    }
                }
                Opcode::Call | Opcode::CallIf => {
                    let Some(call) = function.calls.get(instruction.imm as usize) else {
                        return Err(self.error(LowerErrorKind::OutOfRange(OperandIndex::Call)));
                    };

                    let Some(target) = guest.host_functions.get(call.function) else {
                        return Err(self.error(LowerErrorKind::UnknownHostFunction));
                    };

                    let Some(arguments) = function.call_args(call) else {
                        return Err(
                            self.error(LowerErrorKind::OutOfRange(OperandIndex::CallArguments))
                        );
                    };

                    if arguments.len() != target.parameters.len()
                        || instruction.ty != target.return_type
                    {
                        return Err(self.error(LowerErrorKind::HostSignature));
                    }

                    if argument_register(arguments.len()).is_none() {
                        return Err(self.error(LowerErrorKind::StackArguments));
                    }

                    if !matches!(target.return_type, Type::Void | Type::I32 | Type::I64) {
                        return Err(self.error(LowerErrorKind::HostReturnType));
                    }

                    let mut registers = Vec::with_capacity(arguments.len() + 1);

                    if instruction.opcode == Opcode::Call {
                        registers.push(self.new_register());
                    }

                    for (&argument, &ty) in arguments.iter().zip(&target.parameters) {
                        let supported = matches!(ty, Type::I32 | Type::I64);

                        if !supported || self.value_type(function, argument)? != ty {
                            return Err(self.error(LowerErrorKind::HostArgumentType));
                        }

                        registers.push(self.register(function, argument)?);
                    }

                    if instruction.opcode == Opcode::Call {
                        self.function
                            .instructions
                            .push(Instruction::ContextAddress {
                                destination: registers[0],
                            });

                        let call = Instruction::Call {
                            name: target.name,
                            address: target.address,
                            arguments: registers,
                            destination: result,
                            return_bits: target.return_type.bits(),
                        };
                        self.callback(function, index, call, target.effects);
                    } else {
                        let reads = if target.effects.may_exit {
                            SlotSet::all()
                        } else {
                            target.effects.reads
                        };
                        let flushed = self.pinned_fields(reads);
                        let reloaded = self.pinned_fields(target.effects.writes);

                        for &field in &reloaded {
                            self.materialize_reads(function, field, index);
                        }

                        let call = Instruction::CallIf {
                            condition: self.condition(function, a)?,
                            name: target.name,
                            address: target.address,
                            arguments: registers,
                            destination: result,
                            return_bits: target.return_type.bits(),
                            stores: self.take_stores(a)?,
                            flushed,
                            reloaded,
                        };
                        self.push(function, index, call);
                    }

                    None
                }
                Opcode::StateAddress => Some(Instruction::ContextAddress {
                    destination: result.expect("typed instructions have a result"),
                }),
                Opcode::ExitIf => Some(Instruction::ReturnIf {
                    condition: self.condition(function, a)?,
                    stores: self.take_stores(a)?,
                }),
                Opcode::Exit => {
                    if index + 1 != function.instructions.len() {
                        return Err(self.error(LowerErrorKind::NotLast(instruction.opcode)));
                    }

                    Some(Instruction::Return)
                }
                Opcode::JumpIf | Opcode::Jump => {
                    let Some(target) = function.jump_target(instruction) else {
                        return Err(
                            self.error(LowerErrorKind::OutOfRange(OperandIndex::JumpTarget))
                        );
                    };

                    if instruction.ty != Type::Void {
                        return Err(self.error(LowerErrorKind::ProducesValue(instruction.opcode)));
                    }

                    if instruction.opcode == Opcode::JumpIf {
                        Some(Instruction::JumpIf {
                            condition: self.condition(function, a)?,
                            target,
                            stores: self.take_stores(a)?,
                        })
                    } else {
                        if index + 1 != function.instructions.len() {
                            return Err(self.error(LowerErrorKind::NotLast(instruction.opcode)));
                        }

                        Some(Instruction::Jump { target })
                    }
                }
                Opcode::JumpIndirect | Opcode::JumpReturn => {
                    if index + 1 != function.instructions.len() {
                        return Err(self.error(LowerErrorKind::NotLast(instruction.opcode)));
                    }

                    if instruction.ty != Type::Void {
                        return Err(self.error(LowerErrorKind::ProducesValue(instruction.opcode)));
                    }

                    let ty = self.value_type(function, a)?;

                    if !matches!(ty, Type::I32 | Type::I64) {
                        return Err(self.error(LowerErrorKind::IndirectJumpTarget));
                    }

                    let target = self.register(function, a)?;
                    let bits = self.bits(ty)?;

                    if instruction.opcode == Opcode::JumpIndirect {
                        Some(Instruction::JumpIndirect { target, bits })
                    } else {
                        Some(Instruction::JumpReturn { target, bits })
                    }
                }
                Opcode::PushReturn => {
                    let Some(address) = function.jump_target(instruction) else {
                        return Err(
                            self.error(LowerErrorKind::OutOfRange(OperandIndex::ReturnAddress))
                        );
                    };

                    if instruction.ty != Type::Void {
                        return Err(self.error(LowerErrorKind::ProducesValue(instruction.opcode)));
                    }

                    Some(Instruction::PushReturn {
                        address,
                        scratch: self.new_register(),
                    })
                }
            };

            self.values[index].result = result;

            if let Some(lowered) = lowered {
                self.push(function, index, lowered);
            }
        }

        Ok(())
    }
}
