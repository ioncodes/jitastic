use std::ops::{Deref, DerefMut};

use jit_backend::lower::{LowerState, host_address};
use jit_backend::{
    BinaryOperation, CarryOperation, ConditionKind, ContextSlot, FlagValue, LowerError,
    LowerErrorKind, OperandIndex, PinnedField, Predicate, Source, StateField, StateStore,
    StoreValue,
};
use jit_gir::{
    Condition, Effects, Endian, FlagCondition, Function, Guest, Opcode, Optimizations, SlotSet,
    Type, Value,
};
use jit_mir::{MachineFunction, RegisterClass, VirtualRegister};
use jit_rt::MemoryAccess;

use crate::Instruction;
use crate::instruction::argument_register;

pub struct Lowerer {
    state: LowerState<Instruction>,
    fusions: Vec<Option<Fusion>>,
    raw_loads: Vec<bool>,
    flags_used: Vec<bool>,
    swapped: Vec<(VirtualRegister, u32, VirtualRegister)>,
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
        Self {
            state: LowerState::new(
                "arm64",
                guest,
                access,
                memory_effects,
                optimizations,
                pinned,
            ),
            fusions: Vec::new(),
            raw_loads: Vec::new(),
            flags_used: Vec::new(),
            swapped: Vec::new(),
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
        self.find_fusions(function);

        let fusions = &self.fusions;
        self.state
            .prepare(function, guest, |index| match fusions[index]? {
                Fusion::Extract { source, .. } => Some([Some(source), None]),
                Fusion::Insert { base, value, .. } => Some([Some(base), Some(value)]),
            });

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

            let fusion = self.fusions[index];

            let lowered = match instruction.opcode {
                _ if let Some(fusion) = fusion => {
                    let destination = result.expect("typed instructions have a result");
                    let bits = self.bits(instruction.ty)?;

                    Some(match fusion {
                        Fusion::Extract { source, lsb, width } => Instruction::ExtractBits {
                            destination,
                            source: self.register(function, source)?,
                            bits,
                            lsb,
                            width,
                        },
                        Fusion::Insert {
                            base,
                            value,
                            lsb,
                            width,
                        } => Instruction::InsertBits {
                            destination,
                            base: self.register(function, base)?,
                            value: self.register(function, value)?,
                            bits,
                            lsb,
                            width,
                        },
                    })
                }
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

                        if pinned.is_none() && function.const_value(a) == Some(0) {
                            Some(Instruction::StoreContextZero { bits, offset })
                        } else {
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

                    Some(Instruction::FloatMultiplyAdd {
                        subtract: instruction.opcode == Opcode::Fms,
                        destination: result.expect("typed instructions have a result"),
                        left: self.register(function, a)?,
                        right: self.register(function, b)?,
                        addend: self.register(function, c)?,
                        bits: instruction.ty.bits(),
                    })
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

                    let right = if operation.is_shift()
                        && let Some(count) = function.const_value(b)
                    {
                        Source::Immediate((count % u64::from(bits)) as i32)
                    } else {
                        self.source(function, b, bits)?
                    };

                    Some(Instruction::Binary {
                        operation,
                        bits,
                        destination: result.expect("typed instructions have a result"),
                        output_flags: self.values[index].flags.map(FlagValue::Saved),
                        left: self.register(function, a)?,
                        right,
                        sets_zero: false,
                    })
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
                        sets_zero: false,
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
                        (Opcode::Load, MemoryAccess::Direct | MemoryAccess::Fastmem)
                            if swap && !self.raw_loads[index] =>
                        {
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
                            let constant = function.const_value(b).map(|value| value & ty.mask());

                            match constant {
                                Some(0) => Some(Instruction::StoreDirectZero { address, size }),
                                Some(value) if swap => {
                                    let destination = self.new_register();

                                    self.function.instructions.push(Instruction::Constant {
                                        destination,
                                        bits,
                                        value: swap_constant(value, size),
                                    });

                                    Some(Instruction::StoreDirect {
                                        address,
                                        value: destination,
                                        size,
                                    })
                                }
                                _ => {
                                    let mut value = self.register(function, b)?;
                                    let raw =
                                        matches!(b, Value::Result(_)) && self.raw_loads[b.index()];

                                    if swap && !raw {
                                        let cached =
                                            self.swapped.iter().find(|&&(source, known, _)| {
                                                source == value && known == size
                                            });

                                        value = match cached {
                                            Some(&(_, _, swapped)) => swapped,
                                            None => {
                                                let swapped = self.new_register();

                                                self.function.instructions.push(
                                                    Instruction::ByteSwap {
                                                        destination: swapped,
                                                        source: value,
                                                        size,
                                                    },
                                                );
                                                self.swapped.push((value, size, swapped));
                                                swapped
                                            }
                                        };
                                    }

                                    Some(Instruction::StoreDirect {
                                        address,
                                        value,
                                        size,
                                    })
                                }
                            }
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

                    let mut target = self.register(function, a)?;
                    let bits = self.bits(ty)?;

                    let from_call = matches!(a, Value::Result(_))
                        && function.instructions[a.index()].opcode.is_call();

                    if bits == 32 && from_call {
                        let extended = self.new_register();

                        self.function.instructions.push(Instruction::ZeroExtend {
                            destination: extended,
                            source: target,
                            bits: 32,
                        });

                        target = extended;
                    }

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

fn swap_constant(value: u64, size: u32) -> u64 {
    match size {
        2 => u64::from((value as u16).swap_bytes()),
        4 => u64::from((value as u32).swap_bytes()),
        8 => value.swap_bytes(),
        _ => value,
    }
}

#[derive(Clone, Copy, Debug)]
enum Fusion {
    Extract {
        source: Value,
        lsb: u8,
        width: u8,
    },
    Insert {
        base: Value,
        value: Value,
        lsb: u8,
        width: u8,
    },
}

impl Lowerer {
    fn find_fusions(&mut self, function: &Function) {
        let count = function.instructions.len();

        self.flags_used.clear();
        self.flags_used.resize(count, false);
        self.swapped.clear();
        self.raw_loads.clear();
        self.raw_loads.extend(
            function
                .instructions
                .iter()
                .map(|instruction| instruction.opcode == Opcode::Load && instruction.imm > 1),
        );

        for instruction in &function.instructions {
            let [address, value, _] = instruction.args;

            for operand in instruction.operands(function) {
                let Value::Result(_) = operand else {
                    self.flags_used[operand.index()] = true;
                    continue;
                };

                let load = &function.instructions[operand.index()];
                let copied = instruction.opcode == Opcode::Store
                    && operand == value
                    && operand != address
                    && instruction.imm == load.imm;

                if !copied {
                    self.raw_loads[operand.index()] = false;
                }
            }
        }

        self.fusions.clear();
        let flags_used = &self.flags_used;
        self.fusions.extend((0..count).map(|index| {
            if flags_used[index] {
                None
            } else {
                fusion(function, index)
            }
        }));
    }
}

fn producer(function: &Function, value: Value, ty: Type) -> Option<&jit_gir::Instruction> {
    let Value::Result(_) = value else {
        return None;
    };

    let instruction = &function.instructions[value.index()];
    (instruction.ty == ty).then_some(instruction)
}

fn constant_operand(function: &Function, a: Value, b: Value) -> Option<(Value, u64)> {
    match (function.const_value(a), function.const_value(b)) {
        (None, Some(constant)) => Some((a, constant)),
        (Some(constant), None) => Some((b, constant)),
        _ => None,
    }
}

fn shift_amount(
    function: &Function,
    instruction: &jit_gir::Instruction,
    opcode: Opcode,
    bits: u32,
) -> Option<u32> {
    if instruction.opcode != opcode {
        return None;
    }

    let amount = function.const_value(instruction.args[1])?;
    Some((amount % u64::from(bits)) as u32)
}

fn field(mask: u64, bits: u32) -> Option<(u32, u32)> {
    if mask == 0 {
        return None;
    }

    let lsb = mask.trailing_zeros();
    let width = (mask >> lsb).trailing_ones();

    ((mask >> lsb) >> width == 0 && lsb + width <= bits).then_some((lsb, width))
}

fn fusion(function: &Function, index: usize) -> Option<Fusion> {
    let instruction = &function.instructions[index];
    let ty = instruction.ty;

    if !matches!(ty, Type::I32 | Type::I64) {
        return None;
    }

    let bits = ty.bits();
    let all = ty.mask();
    let [a, b, _] = instruction.args;

    match instruction.opcode {
        Opcode::Band => {
            let (shifted, mask) = constant_operand(function, a, b)?;
            let (0, width) = field(mask & all, bits)? else {
                return None;
            };

            if width == bits {
                return None;
            }

            let source = producer(function, shifted, ty)?;
            let lsb = shift_amount(function, source, Opcode::Lshr, bits)
                .or_else(|| shift_amount(function, source, Opcode::Rotr, bits))?;

            (lsb + width <= bits).then_some(Fusion::Extract {
                source: source.args[0],
                lsb: lsb as u8,
                width: width as u8,
            })
        }
        Opcode::Bor => insertion(function, a, b, ty).or_else(|| insertion(function, b, a, ty)),
        _ => None,
    }
}

fn insertion(function: &Function, kept: Value, piece: Value, ty: Type) -> Option<Fusion> {
    let bits = ty.bits();
    let all = ty.mask();
    let kept = producer(function, kept, ty)?;

    if kept.opcode != Opcode::Band {
        return None;
    }

    let (base, keep) = constant_operand(function, kept.args[0], kept.args[1])?;
    let piece = producer(function, piece, ty)?;

    let (value, lsb, mask) = match piece.opcode {
        Opcode::Band => {
            let (positioned, mask) = constant_operand(function, piece.args[0], piece.args[1])?;
            let mask = mask & all;
            let (lsb, _) = field(mask, bits)?;
            let shifted = producer(function, positioned, ty)
                .filter(|shifted| shift_amount(function, shifted, Opcode::Shl, bits) == Some(lsb));

            match shifted {
                Some(shifted) => (shifted.args[0], lsb, mask),
                None if lsb == 0 => (positioned, 0, mask),
                None => return None,
            }
        }
        Opcode::Shl => {
            let lsb = shift_amount(function, piece, Opcode::Shl, bits)?;
            (piece.args[0], lsb, (all << lsb) & all)
        }
        _ => return None,
    };

    let (field_lsb, width) = field(mask, bits)?;

    (field_lsb == lsb && keep & all == !mask & all && width < bits).then_some(Fusion::Insert {
        base,
        value,
        lsb: lsb as u8,
        width: width as u8,
    })
}
