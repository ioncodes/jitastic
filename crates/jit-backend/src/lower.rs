use jit_gir::{
    Condition, Effects, Function, Guest, InstructionId, Opcode, Optimizations, Slot, SlotSet, Type,
    Value,
};
use jit_mir::{MachineFunction, MachineInstruction, RegisterClass, VirtualRegister};
use jit_rt::MemoryAccess;

use crate::{
    Comparison, ContextSlot, LowerError, LowerErrorKind, PinnedField, Predicate, Source, StateStore,
};

/// The machine instructions that shared lowering code emits.
pub trait LowerInstruction: MachineInstruction {
    fn constant(destination: VirtualRegister, bits: u32, value: u64) -> Self;
    fn compare(comparison: Comparison, destination: VirtualRegister) -> Self;
    fn read_pinned(destination: VirtualRegister, field: PinnedField) -> Self;
    fn flush_pinned(field: PinnedField) -> Self;
    fn reload_pinned(field: PinnedField) -> Self;
}

#[derive(Clone, Copy, Default)]
pub struct Outputs {
    pub result: Option<VirtualRegister>,
    pub flags: Option<VirtualRegister>,
}

/// The instruction set independent state of a lowering pass.
///
/// Backends wrap it in their lowerer and implement the per opcode lowering.
pub struct LowerState<I> {
    pub isa: &'static str,
    pub access: MemoryAccess,
    pub memory_effects: Effects,
    pub optimizations: Optimizations,
    pub pinned: Vec<PinnedField>,
    pub slot_pins: Vec<Option<PinnedField>>,
    pub function: MachineFunction<I>,
    pub values: Vec<Outputs>,
    pub live: Vec<bool>,
    pub last_use: Vec<usize>,
    pub current: usize,
    pub stores: Vec<StateStore>,
    pub store_condition: Option<Value>,
    /// The `GetState` instructions of each pinned field, in program order.
    pinned_reads: Vec<Vec<usize>>,
    /// How many entries of `pinned_reads` each field already materialized.
    materialized: Vec<usize>,
}

impl<I: LowerInstruction> LowerState<I> {
    /// Creates the lowering state for blocks of `guest`.
    pub fn new(
        isa: &'static str,
        guest: &Guest,
        access: MemoryAccess,
        memory_effects: Effects,
        optimizations: Optimizations,
        pinned: Vec<PinnedField>,
    ) -> Self {
        let slot_pins = guest
            .layout
            .slots
            .iter()
            .map(|slot| {
                let offset = i32::try_from(slot.offset).ok()?;
                let context = ContextSlot {
                    offset,
                    bits: slot.ty.bits(),
                };

                pinned.iter().find(|field| field.slot == context).copied()
            })
            .collect();
        let fields = pinned.len();

        Self {
            isa,
            access,
            memory_effects,
            optimizations,
            pinned,
            slot_pins,
            function: MachineFunction::default(),
            values: Vec::new(),
            live: Vec::new(),
            last_use: Vec::new(),
            current: 0,
            stores: Vec::new(),
            store_condition: None,
            pinned_reads: vec![Vec::new(); fields],
            materialized: vec![0; fields],
        }
    }

    /// Returns the position of the pinned field that `slot` lives in.
    fn pin_index(&self, slot: u32) -> Option<usize> {
        let field = self.slot_pins.get(slot as usize).copied().flatten()?;

        self.pinned.iter().position(|&pinned| pinned == field)
    }

    /// Resets the state and computes liveness for `function`.
    ///
    /// `fused` returns the operands of instructions that the backend folds
    /// into a single machine instruction, which replace their GIR operands.
    pub fn prepare(
        &mut self,
        function: &Function,
        guest: &Guest,
        fused: impl Fn(usize) -> Option<[Option<Value>; 2]>,
    ) {
        let operands = |index: usize| {
            let (fused, plain) = match fused(index) {
                Some(fused) => (fused, None),
                None => (
                    [None, None],
                    Some(function.instructions[index].operands(function)),
                ),
            };

            fused
                .into_iter()
                .flatten()
                .chain(plain.into_iter().flatten())
        };

        self.current = 0;
        self.stores.clear();
        self.store_condition = None;

        debug_assert_eq!(
            self.slot_pins.len(),
            guest.layout.slots.len(),
            "the lowerer was created for another guest"
        );

        self.function.clear();
        self.values.clear();
        self.values
            .resize(function.instructions.len(), Outputs::default());
        self.live.clear();
        self.live
            .resize(function.instructions.len(), !self.optimizations.dead_code);
        self.last_use.clear();
        self.last_use.resize(function.instructions.len(), 0);

        for reads in &mut self.pinned_reads {
            reads.clear();
        }

        self.materialized.fill(0);

        for index in 0..function.instructions.len() {
            let instruction = &function.instructions[index];

            for operand in operands(index) {
                self.last_use[operand.index()] = index;
            }

            match instruction.opcode {
                Opcode::LoadHost | Opcode::StoreHost => {
                    let (base, _) = host_address(function, instruction.args[0]);
                    self.last_use[base.index()] = index;
                }
                Opcode::GetState => {
                    if let Some(pin) = self.pin_index(instruction.imm) {
                        self.pinned_reads[pin].push(index);
                    }
                }
                _ => {}
            }
        }

        // Comparisons extend the last use of their operands and liveness
        // flows from uses to definitions. Both walk backwards and touch
        // separate state, so they share one walk.
        let dead_code = self.optimizations.dead_code;

        for index in (0..function.instructions.len()).rev() {
            let instruction = &function.instructions[index];

            if instruction.opcode == Opcode::Icmp {
                let last = self.last_use[index];

                for operand in instruction.operands(function) {
                    let use_index = &mut self.last_use[operand.index()];
                    *use_index = (*use_index).max(last);
                }
            }

            if !dead_code {
                continue;
            }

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

            for operand in operands(index) {
                self.live[operand.index()] = true;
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
    }

    pub fn error(&self, kind: LowerErrorKind) -> LowerError {
        LowerError {
            isa: self.isa,
            instruction: self.current,
            kind,
        }
    }

    pub fn register(
        &mut self,
        function: &Function,
        value: Value,
    ) -> Result<VirtualRegister, LowerError> {
        if value.index() >= self.current {
            return Err(self.error(LowerErrorKind::Undefined(value)));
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
            return Err(self.error(LowerErrorKind::UndefinedFlags));
        }

        let instruction = &function.instructions[value.index()];

        let (destination, lowered) = match instruction.opcode {
            Opcode::Iconst => {
                let bits = self.bits(instruction.ty)?;
                let constant = function
                    .const_value(value)
                    .expect("constants are validated when they are lowered");
                let destination = self.new_register();

                let lowered = I::constant(destination, bits, constant & instruction.ty.mask());

                (destination, lowered)
            }
            Opcode::Icmp => {
                let comparison = self.comparison(function, instruction)?;
                let destination = self.new_register();

                let lowered = I::compare(comparison, destination);

                (destination, lowered)
            }
            Opcode::GetState => {
                let pinned = self.slot_pins.get(instruction.imm as usize).copied();

                let Some(field) = pinned.flatten() else {
                    return Err(self.error(LowerErrorKind::Undefined(value)));
                };

                let destination = self.new_register();
                self.push(function, value.index(), I::read_pinned(destination, field));

                return Ok(destination);
            }
            _ => return Err(self.error(LowerErrorKind::Undefined(value))),
        };

        self.push(function, value.index(), lowered);
        self.values[value.index()].result = Some(destination);

        Ok(destination)
    }

    /// Copies the pinned `field` into a register for every live read before
    /// `index` that is still used after it.
    ///
    /// `index` must not decrease between calls for the same function.
    pub fn materialize_reads(&mut self, function: &Function, field: PinnedField, index: usize) {
        let Some(pin) = self.pinned.iter().position(|&pinned| pinned == field) else {
            return;
        };

        let mut next = self.materialized[pin];

        while let Some(&earlier) = self.pinned_reads[pin].get(next) {
            if earlier >= index {
                break;
            }

            next += 1;

            if !self.live[earlier]
                || self.values[earlier].result.is_some()
                || self.last_use[earlier] <= index
            {
                continue;
            }

            let destination = self.new_register();
            self.push(function, earlier, I::read_pinned(destination, field));
            self.values[earlier].result = Some(destination);
        }

        self.materialized[pin] = next;
    }

    pub fn pinned_fields(&self, slots: SlotSet) -> Vec<PinnedField> {
        self.slot_pins
            .iter()
            .enumerate()
            .filter(|&(index, _)| slots.contains(Slot(index as u16)))
            .filter_map(|(_, &field)| field)
            .collect()
    }

    pub fn callback(&mut self, function: &Function, index: usize, call: I, effects: Effects) {
        let reads = if effects.may_exit {
            SlotSet::all()
        } else {
            effects.reads
        };

        for field in self.pinned_fields(reads) {
            self.function.instructions.push(I::flush_pinned(field));
        }

        let reloaded = self.pinned_fields(effects.writes);

        for &field in &reloaded {
            self.materialize_reads(function, field, index);
        }

        self.push(function, index, call);

        for field in reloaded {
            self.function.instructions.push(I::reload_pinned(field));
        }
    }

    pub fn take_stores(&mut self, condition: Value) -> Result<Vec<StateStore>, LowerError> {
        if !self.stores.is_empty() && self.store_condition != Some(condition) {
            return Err(self.error(LowerErrorKind::StoreConditionMismatch));
        }

        self.store_condition = None;

        Ok(std::mem::take(&mut self.stores))
    }

    pub fn push(&mut self, function: &Function, index: usize, lowered: I) {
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

    pub fn source(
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

    pub fn comparison(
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

    pub fn condition(
        &mut self,
        function: &Function,
        value: Value,
    ) -> Result<Predicate, LowerError> {
        if self.value_type(function, value)? != Type::Bool {
            return Err(self.error(LowerErrorKind::NonBooleanCondition));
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

    pub fn value_type(&self, function: &Function, value: Value) -> Result<Type, LowerError> {
        match function.instructions.get(value.index()) {
            Some(_) => Ok(function.value_type(value)),
            None => Err(self.error(LowerErrorKind::InvalidValue(value))),
        }
    }

    pub fn bits(&self, ty: Type) -> Result<u32, LowerError> {
        match ty {
            Type::Bool | Type::I32 | Type::F32 | Type::Flags => Ok(32),
            Type::I64 | Type::F64 => Ok(64),
            Type::F32X4 => Ok(128),
            _ => Err(self.error(LowerErrorKind::UnsupportedType(ty))),
        }
    }

    pub fn new_register(&mut self) -> VirtualRegister {
        self.function.new_register(RegisterClass::Integer)
    }
}

pub fn host_address(function: &Function, address: Value) -> (Value, i32) {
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
