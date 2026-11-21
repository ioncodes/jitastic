use std::fmt;

use jit_gir::{
    Condition, Effects, Endian, FlagCondition, Function, Guest, InstructionId, Opcode,
    Optimizations, Slot, SlotSet, Type, Value,
};
use jit_mir::{MachineFunction, RegisterClass, VirtualRegister};
use jit_rt::MemoryAccess;

use crate::{
    BinaryOperation, CallingConvention, CarryOperation, Comparison, ContextSlot, FlagValue,
    Instruction, PinnedField, Predicate, Source, StateField, StateStore, StoreValue,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowerError {
    pub instruction: usize,
    pub message: String,
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "arm64 lowering error at instruction {}: {}",
            self.instruction, self.message
        )
    }
}

impl std::error::Error for LowerError {}

#[derive(Clone, Copy, Default)]
struct Outputs {
    result: Option<VirtualRegister>,
    flags: Option<VirtualRegister>,
}

pub struct Lowerer {
    convention: CallingConvention,
    access: MemoryAccess,
    memory_effects: Effects,
    optimizations: Optimizations,
    pinned: Vec<PinnedField>,
    slot_pins: Vec<Option<PinnedField>>,
    function: MachineFunction<Instruction>,
    values: Vec<Outputs>,
    live: Vec<bool>,
    last_use: Vec<usize>,
    fusions: Vec<Option<Fusion>>,
    raw_loads: Vec<bool>,
    swapped: Vec<(VirtualRegister, u32, VirtualRegister)>,
    current: usize,
    stores: Vec<StateStore>,
    store_condition: Option<Value>,
}

impl Default for Lowerer {
    fn default() -> Self {
        Self::new(
            CallingConvention::native(),
            MemoryAccess::Direct,
            Effects::ALL,
            Optimizations::default(),
            Vec::new(),
        )
    }
}

impl Lowerer {
    pub fn new(
        convention: CallingConvention,
        access: MemoryAccess,
        memory_effects: Effects,
        optimizations: Optimizations,
        pinned: Vec<PinnedField>,
    ) -> Self {
        Self {
            convention,
            access,
            memory_effects,
            optimizations,
            pinned,
            slot_pins: Vec::new(),
            function: MachineFunction::default(),
            values: Vec::new(),
            live: Vec::new(),
            last_use: Vec::new(),
            fusions: Vec::new(),
            raw_loads: Vec::new(),
            swapped: Vec::new(),
            current: 0,
            stores: Vec::new(),
            store_condition: None,
        }
    }

    pub fn function(&self) -> &MachineFunction<Instruction> {
        &self.function
    }

    pub fn lower(
        &mut self,
        function: &Function,
        guest: &Guest,
    ) -> Result<&mut MachineFunction<Instruction>, LowerError> {
        self.current = 0;
        self.stores.clear();
        self.store_condition = None;

        self.slot_pins.clear();

        for slot in &guest.layout.slots {
            let pinned = match i32::try_from(slot.offset) {
                Ok(offset) => {
                    let context = ContextSlot {
                        offset,
                        bits: slot.ty.bits(),
                    };

                    self.pinned
                        .iter()
                        .find(|field| field.slot == context)
                        .copied()
                }
                Err(_) => None,
            };

            self.slot_pins.push(pinned);
        }

        self.function.clear();
        self.values.clear();
        self.values
            .resize(function.instructions.len(), Outputs::default());
        self.live.clear();
        self.live
            .resize(function.instructions.len(), !self.optimizations.dead_code);
        self.last_use.clear();
        self.last_use.resize(function.instructions.len(), 0);
        self.find_fusions(function);

        for index in 0..function.instructions.len() {
            let instruction = &function.instructions[index];

            for operand in self.effective_operands(function, index) {
                self.last_use[operand.index()] = index;
            }

            if matches!(instruction.opcode, Opcode::LoadHost | Opcode::StoreHost) {
                let (base, _) = host_address(function, instruction.args[0]);
                self.last_use[base.index()] = index;
            }
        }

        for index in (0..function.instructions.len()).rev() {
            let instruction = &function.instructions[index];

            if instruction.opcode != Opcode::Icmp {
                continue;
            }

            let last = self.last_use[index];

            for operand in instruction.operands(function) {
                let use_index = &mut self.last_use[operand.index()];
                *use_index = (*use_index).max(last);
            }
        }

        if self.optimizations.dead_code {
            for index in (0..function.instructions.len()).rev() {
                let instruction = &function.instructions[index];

                if !instruction.opcode.is_pure() {
                    self.live[index] = true;
                }

                if !self.live[index] {
                    continue;
                }

                if matches!(instruction.opcode, Opcode::LoadHost | Opcode::StoreHost) {
                    let (base, _) = host_address(function, instruction.args[0]);
                    self.live[base.index()] = true;

                    if instruction.opcode == Opcode::StoreHost {
                        self.live[instruction.args[1].index()] = true;
                    }

                    continue;
                }

                for operand in self.effective_operands(function, index) {
                    self.live[operand.index()] = true;
                }
            }
        }

        for (index, instruction) in function.instructions.iter().enumerate() {
            if !self.live[index] {
                continue;
            }

            for operand in instruction.operands(function) {
                let Value::Flags(_) = operand else {
                    continue;
                };

                if self.values[operand.index()].flags.is_none() {
                    let register = self.new_register();
                    self.values[operand.index()].flags = Some(register);
                }
            }
        }

        self.lower_inner(function, guest)
            .inspect_err(|_| self.function.clear())?;

        Ok(&mut self.function)
    }

    fn error(&self, message: impl Into<String>) -> LowerError {
        LowerError {
            instruction: self.current,
            message: message.into(),
        }
    }

    fn register(
        &mut self,
        function: &Function,
        value: Value,
    ) -> Result<VirtualRegister, LowerError> {
        if value.index() >= self.current {
            return Err(self.error(format!("{value} is not defined before use")));
        }

        let outputs = self.values[value.index()];

        let register = match value {
            Value::Result(_) => outputs.result,
            Value::Flags(_) => outputs.flags,
        };

        if let Some(register) = register {
            return Ok(register);
        }

        if matches!(value, Value::Flags(_)) {
            return Err(self.error("flags result is not defined"));
        }

        let instruction = &function.instructions[value.index()];

        let (destination, lowered) = match instruction.opcode {
            Opcode::Iconst => {
                let bits = self.bits(instruction.ty)?;
                let constant = function
                    .const_value(value)
                    .expect("constants are validated when they are lowered");
                let destination = self.new_register();

                let lowered = Instruction::Constant {
                    destination,
                    bits,
                    value: constant & instruction.ty.mask(),
                };

                (destination, lowered)
            }
            Opcode::Icmp => {
                let comparison = self.comparison(function, instruction)?;
                let destination = self.new_register();

                let lowered = Instruction::Compare {
                    comparison,
                    destination,
                };

                (destination, lowered)
            }
            Opcode::GetState => {
                let pinned = self.slot_pins.get(instruction.imm as usize).copied();

                let Some(field) = pinned.flatten() else {
                    return Err(self.error(format!("{value} is not defined before use")));
                };

                let destination = self.new_register();
                self.push(
                    function,
                    value.index(),
                    Instruction::ReadPinned { destination, field },
                );

                return Ok(destination);
            }
            _ => return Err(self.error(format!("{value} is not defined before use"))),
        };

        self.push(function, value.index(), lowered);
        self.values[value.index()].result = Some(destination);

        Ok(destination)
    }

    fn materialize_reads(&mut self, function: &Function, field: PinnedField, index: usize) {
        for earlier in 0..index {
            let instruction = &function.instructions[earlier];
            let pinned = instruction.opcode == Opcode::GetState
                && self
                    .slot_pins
                    .get(instruction.imm as usize)
                    .copied()
                    .flatten()
                    == Some(field);

            if !pinned
                || !self.live[earlier]
                || self.values[earlier].result.is_some()
                || self.last_use[earlier] <= index
            {
                continue;
            }

            let destination = self.new_register();
            self.push(
                function,
                earlier,
                Instruction::ReadPinned { destination, field },
            );
            self.values[earlier].result = Some(destination);
        }
    }

    fn pinned_fields(&self, slots: SlotSet) -> Vec<PinnedField> {
        self.slot_pins
            .iter()
            .enumerate()
            .filter(|&(index, _)| slots.contains(Slot(index as u16)))
            .filter_map(|(_, &field)| field)
            .collect()
    }

    fn callback(&mut self, function: &Function, index: usize, call: Instruction, effects: Effects) {
        let reads = if effects.may_exit {
            SlotSet::all()
        } else {
            effects.reads
        };

        for field in self.pinned_fields(reads) {
            self.function
                .instructions
                .push(Instruction::FlushPinned { field });
        }

        let reloaded = self.pinned_fields(effects.writes);

        for &field in &reloaded {
            self.materialize_reads(function, field, index);
        }

        self.push(function, index, call);

        for field in reloaded {
            self.function
                .instructions
                .push(Instruction::ReloadPinned { field });
        }
    }

    fn take_stores(&mut self, condition: Value) -> Result<Vec<StateStore>, LowerError> {
        if !self.stores.is_empty() && self.store_condition != Some(condition) {
            return Err(
                self.error("set_state_if condition differs from its conditional instruction")
            );
        }

        self.store_condition = None;

        Ok(std::mem::take(&mut self.stores))
    }

    fn push(&mut self, function: &Function, index: usize, lowered: Instruction) {
        let machine_index = self.function.instructions.len() as u32;

        self.function.instructions.push(lowered);

        let comment = function
            .instruction_comments
            .get(&InstructionId(index as u32));

        if let Some(comment) = comment {
            self.function
                .instruction_comments
                .insert(machine_index, comment.clone());
        }
    }

    fn source(
        &mut self,
        function: &Function,
        value: Value,
        bits: u32,
    ) -> Result<Source, LowerError> {
        if value.index() < self.current
            && let Some(constant) = function.const_value(value)
        {
            let immediate = if bits == 32 {
                Some(constant as u32 as i32)
            } else {
                i32::try_from(constant as i64).ok()
            };

            if let Some(immediate) = immediate {
                return Ok(Source::Immediate(immediate));
            }
        }

        Ok(Source::Register(self.register(function, value)?))
    }

    fn comparison(
        &mut self,
        function: &Function,
        instruction: &jit_gir::Instruction,
    ) -> Result<Comparison, LowerError> {
        let [a, b, _] = instruction.args;
        let bits = self.bits(self.value_type(function, a)?)?;

        let swap = function.const_value(a).is_some() && function.const_value(b).is_none();

        let (condition, left, right) = if swap {
            (instruction.cc().swapped(), b, a)
        } else {
            (instruction.cc(), a, b)
        };

        Ok(Comparison {
            condition,
            bits,
            left: self.register(function, left)?,
            right: self.source(function, right, bits)?,
            reuse_flags: false,
        })
    }

    fn condition(&mut self, function: &Function, value: Value) -> Result<Predicate, LowerError> {
        if self.value_type(function, value)? != Type::Bool {
            return Err(self.error("condition must be boolean"));
        }

        let instruction = &function.instructions[value.index()];

        if instruction.opcode == Opcode::Icmp && value.index() < self.current {
            return self
                .comparison(function, instruction)
                .map(Predicate::Compare);
        }

        Ok(Predicate::Compare(Comparison {
            condition: Condition::Ne,
            bits: 32,
            left: self.register(function, value)?,
            right: Source::Immediate(0),
            reuse_flags: false,
        }))
    }

    fn value_type(&self, function: &Function, value: Value) -> Result<Type, LowerError> {
        match function.instructions.get(value.index()) {
            Some(_) => Ok(function.value_type(value)),
            None => Err(self.error(format!("invalid value {value}"))),
        }
    }

    fn bits(&self, ty: Type) -> Result<u32, LowerError> {
        match ty {
            Type::Bool | Type::I32 | Type::F32 | Type::Flags => Ok(32),
            Type::I64 | Type::F64 => Ok(64),
            Type::F32X4 => Ok(128),
            _ => Err(self.error(format!("unsupported type {ty}"))),
        }
    }

    fn new_register(&mut self) -> VirtualRegister {
        self.function.new_register(RegisterClass::Integer)
    }

    fn lower_inner(&mut self, function: &Function, guest: &Guest) -> Result<(), LowerError> {
        self.function.name.clone_from(&function.name);
        self.function.comment.clone_from(&function.comment);

        self.current = function.instructions.len().saturating_sub(1);

        if !function.is_terminated() {
            return Err(self.error("function must end in exit or jump"));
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
                return Err(self.error("set_state_if must precede a conditional call or exit"));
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
                _ if fusion.is_some() => {
                    let destination = result.expect("typed instructions have a result");
                    let bits = self.bits(instruction.ty)?;

                    Some(match fusion.expect("checked above") {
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
                        return Err(self.error("constant index out of range"));
                    }

                    None
                }
                Opcode::GetState | Opcode::SetState => {
                    let Some(slot) = guest.layout.slots.get(instruction.imm as usize) else {
                        return Err(self.error("slot index out of range"));
                    };

                    self.bits(slot.ty)?;

                    let bits = slot.size * 8;

                    let offset = i32::try_from(slot.offset)
                        .map_err(|_| self.error("context offset exceeds signed displacement"))?;
                    let pinned = self.slot_pins[instruction.imm as usize];

                    if instruction.opcode == Opcode::GetState {
                        if instruction.ty != slot.ty {
                            return Err(self.error("get_state type mismatch"));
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
                            return Err(self.error("set_state type mismatch"));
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
                        return Err(self.error("slot index out of range"));
                    };

                    self.bits(slot.ty)?;

                    if self.value_type(function, a)? != slot.ty {
                        return Err(self.error("set_state_if type mismatch"));
                    }

                    if self.store_condition.is_some_and(|condition| condition != b) {
                        return Err(self.error("set_state_if conditions differ"));
                    }

                    let offset = i32::try_from(slot.offset)
                        .map_err(|_| self.error("context offset exceeds signed displacement"))?;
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
                        return Err(self.error("division type mismatch"));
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
                        return Err(self.error("floating point comparison type mismatch"));
                    }

                    let condition = jit_gir::FloatCondition::try_from(instruction.imm)
                        .map_err(|_| self.error("invalid floating point condition"))?;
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
                        return Err(self.error("fma type mismatch"));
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
                        return Err(self.error("floating point unary type mismatch"));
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
                        return Err(self.error("floating point operand type mismatch"));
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
                        return Err(self.error("binary operand type mismatch"));
                    }

                    if instruction.ty == Type::Bool && !instruction.opcode.is_bitwise() {
                        return Err(self.error("boolean arithmetic is unsupported"));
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
                        return Err(self.error("shuffle operands must hold f32 lanes"));
                    }

                    Some(Instruction::Shuffle {
                        destination: result.expect("typed instructions have a result"),
                        left: self.register(function, a)?,
                        right: self.register(function, b)?,
                        selector: u8::try_from(instruction.imm)
                            .map_err(|_| self.error("invalid shuffle selector"))?,
                    })
                }
                Opcode::ExtractLane => {
                    if instruction.ty != Type::F32
                        || self.value_type(function, a)? != Type::F32X4
                        || instruction.imm >= 4
                    {
                        return Err(self.error("invalid lane extraction"));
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
                        return Err(self.error("unsupported byte swap width"));
                    }

                    Some(Instruction::ByteSwap {
                        destination: result.expect("typed instructions have a result"),
                        source: self.register(function, a)?,
                        size: instruction.imm,
                    })
                }
                Opcode::Bnot => {
                    if !instruction.ty.is_int() || self.value_type(function, a)? != instruction.ty {
                        return Err(self.error("bnot lowering requires an integer operand"));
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
                        return Err(self.error(format!("{} width mismatch", instruction.opcode)));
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
                        return Err(self.error("invalid in-register sign extension"));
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
                        return Err(self.error("clz lowering requires an integer operand"));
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
                        return Err(self.error("carry operand type mismatch"));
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
                        return Err(self.error("comparison type mismatch"));
                    }

                    self.bits(left_type)?;

                    let condition = Condition::try_from(instruction.imm)
                        .map_err(|_| self.error("invalid comparison condition"))?;

                    let signed = matches!(
                        condition,
                        Condition::Slt | Condition::Sle | Condition::Sgt | Condition::Sge
                    );

                    if left_type == Type::Bool && signed {
                        return Err(self.error("signed boolean comparisons are not supported"));
                    }

                    None
                }
                Opcode::TestFlags => {
                    if instruction.ty != Type::Bool || self.value_type(function, a)? != Type::Flags
                    {
                        return Err(self.error("test_flags type mismatch"));
                    }

                    let condition = FlagCondition::try_from(instruction.imm)
                        .map_err(|_| self.error("invalid flag condition"))?;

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
                        return Err(self.error("select type mismatch"));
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
                        return Err(self.error("invalid host memory access"));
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
                        return Err(self.error("guest memory is not configured"));
                    };

                    if !matches!(self.value_type(function, a)?, Type::I32 | Type::I64) {
                        return Err(self.error("unsupported memory address type"));
                    }

                    let ty = if instruction.opcode == Opcode::Load {
                        instruction.ty
                    } else {
                        self.value_type(function, b)?
                    };

                    let bits = self.bits(ty)?;
                    let size = instruction.imm;

                    if !ty.is_valid_access_size(size) {
                        return Err(self.error("invalid memory access size"));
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
                                convention: self.convention,
                            };

                            self.callback(function, index, load, self.memory_effects);

                            None
                        }
                        (Opcode::Load, MemoryAccess::Direct | MemoryAccess::Fastmem)
                            if swap && self.raw_loads[index] =>
                        {
                            Some(Instruction::LoadDirect {
                                destination: result.expect("typed instructions have a result"),
                                address,
                                size,
                                bits,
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
                                convention: self.convention,
                            };

                            self.callback(function, index, store, self.memory_effects);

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
                        return Err(self.error("call index out of range"));
                    };

                    let Some(target) = guest.host_functions.get(call.function) else {
                        return Err(self.error("unknown host function"));
                    };

                    let Some(arguments) = function.call_args(call) else {
                        return Err(self.error("call arguments out of range"));
                    };

                    if arguments.len() != target.parameters.len()
                        || instruction.ty != target.return_type
                    {
                        return Err(self.error("host call signature mismatch"));
                    }

                    if self.convention.argument_register(arguments.len()).is_none() {
                        return Err(self.error("calls with stack arguments are not supported yet"));
                    }

                    if !matches!(target.return_type, Type::Void | Type::I32 | Type::I64) {
                        return Err(self.error("unsupported host return type"));
                    }

                    let mut registers = Vec::with_capacity(arguments.len() + 1);

                    if instruction.opcode == Opcode::Call {
                        registers.push(self.new_register());
                    }

                    for (&argument, &ty) in arguments.iter().zip(&target.parameters) {
                        let supported = matches!(ty, Type::I32 | Type::I64);

                        if !supported || self.value_type(function, argument)? != ty {
                            return Err(self.error("unsupported or mismatched host argument type"));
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
                            convention: self.convention,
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
                            convention: self.convention,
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
                        return Err(self.error("exit must be the last instruction"));
                    }

                    Some(Instruction::Return)
                }
                Opcode::JumpIf | Opcode::Jump => {
                    let Some(target) = function.jump_target(instruction) else {
                        return Err(self.error("jump target index out of range"));
                    };

                    if instruction.ty != Type::Void {
                        return Err(self.error("jump cannot produce a value"));
                    }

                    if instruction.opcode == Opcode::JumpIf {
                        Some(Instruction::JumpIf {
                            condition: self.condition(function, a)?,
                            target,
                            stores: self.take_stores(a)?,
                        })
                    } else {
                        if index + 1 != function.instructions.len() {
                            return Err(self.error("jump must be the last instruction"));
                        }

                        Some(Instruction::Jump { target })
                    }
                }
                Opcode::JumpIndirect | Opcode::JumpReturn => {
                    if index + 1 != function.instructions.len() {
                        return Err(self.error("indirect jump must be the last instruction"));
                    }

                    if instruction.ty != Type::Void {
                        return Err(self.error("indirect jump cannot produce a value"));
                    }

                    let ty = self.value_type(function, a)?;

                    if !matches!(ty, Type::I32 | Type::I64) {
                        return Err(self.error("indirect jump target must be an integer address"));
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
                        return Err(self.error("return address index out of range"));
                    };

                    if instruction.ty != Type::Void {
                        return Err(self.error("push_return cannot produce a value"));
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

fn host_address(function: &Function, address: Value) -> (Value, i32) {
    let Value::Result(_) = address else {
        return (address, 0);
    };

    let instruction = function.instruction(address);

    if instruction.opcode != Opcode::Iadd {
        return (address, 0);
    }

    let [left, right, _] = instruction.args;
    let displacement = |value| {
        function
            .const_value(value)
            .and_then(|constant| i32::try_from(constant as i64).ok())
    };

    match (displacement(right), displacement(left)) {
        (Some(offset), _) => (left, offset),
        (None, Some(offset)) => (right, offset),
        (None, None) => (address, 0),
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
    fn effective_operands<'a>(
        &self,
        function: &'a Function,
        index: usize,
    ) -> impl Iterator<Item = Value> + use<'a> {
        let (fused, plain) = match self.fusions[index] {
            Some(Fusion::Extract { source, .. }) => ([Some(source), None], None),
            Some(Fusion::Insert { base, value, .. }) => ([Some(base), Some(value)], None),
            None => (
                [None, None],
                Some(function.instructions[index].operands(function)),
            ),
        };

        fused
            .into_iter()
            .flatten()
            .chain(plain.into_iter().flatten())
    }

    fn find_fusions(&mut self, function: &Function) {
        let count = function.instructions.len();
        let mut flags_used = vec![false; count];

        for instruction in &function.instructions {
            for operand in instruction.operands(function) {
                if let Value::Flags(_) = operand {
                    flags_used[operand.index()] = true;
                }
            }
        }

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
