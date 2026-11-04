use std::fmt;

use jit_gir::{
    Condition, Endian, Function, Guest, InstructionId, Opcode, Optimizations, Slot, Type, Value,
};
use jit_mir::{MachineFunction, RegisterClass, VirtualRegister};
use jit_rt::MemoryAccess;

use crate::{BinaryOperation, CallingConvention, Comparison, ContextSlot, Instruction, Source};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowerError {
    pub instruction: usize,
    pub message: String,
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "x64 lowering error at instruction {}: {}",
            self.instruction, self.message
        )
    }
}

impl std::error::Error for LowerError {}

pub struct Lowerer {
    convention: CallingConvention,
    access: MemoryAccess,
    optimizations: Optimizations,
    function: MachineFunction<Instruction>,
    values: Vec<Option<VirtualRegister>>,
    live: Vec<bool>,
    pc: Option<ContextSlot>,
    current: usize,
}

impl Default for Lowerer {
    fn default() -> Self {
        Self::new(
            CallingConvention::native(),
            MemoryAccess::Direct,
            Optimizations::default(),
        )
    }
}

impl Lowerer {
    pub fn new(
        convention: CallingConvention,
        access: MemoryAccess,
        optimizations: Optimizations,
    ) -> Self {
        Self {
            convention,
            access,
            optimizations,
            function: MachineFunction::default(),
            values: Vec::new(),
            live: Vec::new(),
            pc: None,
            current: 0,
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

        self.pc = match guest.program_counter {
            Some(slot) => Some(self.program_counter(guest, slot)?),
            None => None,
        };

        self.function.clear();
        self.values.clear();
        self.values.resize(function.instructions.len(), None);
        self.live.clear();
        self.live
            .resize(function.instructions.len(), !self.optimizations.dead_code);

        if self.optimizations.dead_code {
            for index in (0..function.instructions.len()).rev() {
                let instruction = &function.instructions[index];

                if !instruction.opcode.is_pure() {
                    self.live[index] = true;
                }

                if self.live[index] {
                    for operand in instruction.operands(function) {
                        self.live[operand.index()] = true;
                    }
                }
            }
        }

        self.lower_inner(function, guest)
            .inspect_err(|_| self.function.clear())?;

        Ok(&mut self.function)
    }

    fn program_counter(&self, guest: &Guest, slot: Slot) -> Result<ContextSlot, LowerError> {
        let Some(slot) = guest.layout.slots.get(slot.index()) else {
            return Err(self.error("program counter slot out of range"));
        };

        if !matches!(slot.ty, Type::I32 | Type::I64) {
            return Err(self.error("program counter must be I32 or I64"));
        }

        let offset = i32::try_from(slot.offset)
            .map_err(|_| self.error("program counter offset exceeds signed displacement"))?;

        Ok(ContextSlot {
            offset,
            bits: slot.ty.bits(),
        })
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

        if let Some(register) = self.values[value.index()] {
            return Ok(register);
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
            _ => return Err(self.error(format!("{value} is not defined before use"))),
        };

        self.push(function, value.index(), lowered);
        self.values[value.index()] = Some(destination);

        Ok(destination)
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
        let [a, b] = instruction.args;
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
        })
    }

    fn condition(&mut self, function: &Function, value: Value) -> Result<Comparison, LowerError> {
        if self.value_type(function, value)? != Type::Bool {
            return Err(self.error("condition must be boolean"));
        }

        let instruction = &function.instructions[value.index()];

        if instruction.opcode == Opcode::Icmp && value.index() < self.current {
            return self.comparison(function, instruction);
        }

        Ok(Comparison {
            condition: Condition::Ne,
            bits: 32,
            left: self.register(function, value)?,
            right: Source::Immediate(0),
        })
    }

    fn value_type(&self, function: &Function, value: Value) -> Result<Type, LowerError> {
        match function.instructions.get(value.index()) {
            Some(definition) => Ok(definition.ty),
            None => Err(self.error(format!("invalid value {value}"))),
        }
    }

    fn bits(&self, ty: Type) -> Result<u32, LowerError> {
        match ty {
            Type::Bool | Type::I32 => Ok(32),
            Type::I64 => Ok(64),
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

            let deferred = matches!(instruction.opcode, Opcode::Iconst | Opcode::Icmp);

            let result = if instruction.has_result() && !deferred {
                self.bits(instruction.ty)?;
                Some(self.new_register())
            } else {
                None
            };

            let [a, b] = instruction.args;

            let lowered = match instruction.opcode {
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

                    let bits = if slot.ty == Type::Bool {
                        8
                    } else {
                        slot.ty.bits()
                    };

                    let offset = i32::try_from(slot.offset)
                        .map_err(|_| self.error("context offset exceeds signed displacement"))?;

                    if instruction.opcode == Opcode::GetState {
                        if instruction.ty != slot.ty {
                            return Err(self.error("get_state type mismatch"));
                        }

                        Some(Instruction::LoadContext {
                            destination: result.expect("typed instructions have a result"),
                            bits,
                            offset,
                        })
                    } else {
                        if self.value_type(function, a)? != slot.ty {
                            return Err(self.error("set_state type mismatch"));
                        }

                        Some(Instruction::StoreContext {
                            source: self.register(function, a)?,
                            bits,
                            offset,
                        })
                    }
                }
                Opcode::Iadd | Opcode::Isub | Opcode::Band | Opcode::Bor | Opcode::Bxor => {
                    let left_type = self.value_type(function, a)?;
                    let right_type = self.value_type(function, b)?;

                    if left_type != instruction.ty || right_type != instruction.ty {
                        return Err(self.error("binary operand type mismatch"));
                    }

                    if instruction.ty == Type::Bool && !instruction.opcode.is_bitwise() {
                        return Err(self.error("boolean arithmetic is unsupported"));
                    }

                    let operation = match instruction.opcode {
                        Opcode::Iadd => BinaryOperation::Add,
                        Opcode::Isub => BinaryOperation::Subtract,
                        Opcode::Band => BinaryOperation::And,
                        Opcode::Bor => BinaryOperation::Or,
                        Opcode::Bxor => BinaryOperation::Xor,
                        _ => unreachable!(),
                    };

                    let bits = self.bits(instruction.ty)?;

                    Some(Instruction::Binary {
                        operation,
                        bits,
                        destination: result.expect("typed instructions have a result"),
                        left: self.register(function, a)?,
                        right: self.source(function, b, bits)?,
                    })
                }
                Opcode::Icmp => {
                    let left_type = self.value_type(function, a)?;
                    let right_type = self.value_type(function, b)?;

                    if instruction.ty != Type::Bool || left_type != right_type {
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
                Opcode::Select => {
                    if self.value_type(function, a)? != instruction.ty
                        || self.value_type(function, b)? != instruction.ty
                    {
                        return Err(self.error("select type mismatch"));
                    }

                    let condition = self.condition(function, instruction.select_cond())?;

                    Some(Instruction::Select {
                        bits: self.bits(instruction.ty)?,
                        destination: result.expect("typed instructions have a result"),
                        condition,
                        on_true: self.register(function, a)?,
                        on_false: self.register(function, b)?,
                    })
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
                        (Opcode::Load, MemoryAccess::Callbacks) => Some(Instruction::LoadMemory {
                            destination: result.expect("typed instructions have a result"),
                            address,
                            size,
                            bits,
                            convention: self.convention,
                        }),
                        (Opcode::Load, MemoryAccess::Direct) if swap => {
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
                        (Opcode::Load, MemoryAccess::Direct) => Some(Instruction::LoadDirect {
                            destination: result.expect("typed instructions have a result"),
                            address,
                            size,
                            bits,
                        }),
                        (_, MemoryAccess::Callbacks) => Some(Instruction::StoreMemory {
                            address,
                            value: self.register(function, b)?,
                            size,
                            convention: self.convention,
                        }),
                        (_, MemoryAccess::Direct) => {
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
                Opcode::Call => {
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

                    let context = self.new_register();
                    let mut registers = Vec::with_capacity(arguments.len() + 1);
                    registers.push(context);

                    for (&argument, &ty) in arguments.iter().zip(&target.parameters) {
                        let supported = matches!(ty, Type::I32 | Type::I64);

                        if !supported || self.value_type(function, argument)? != ty {
                            return Err(self.error("unsupported or mismatched host argument type"));
                        }

                        registers.push(self.register(function, argument)?);
                    }

                    self.function
                        .instructions
                        .push(Instruction::ContextAddress {
                            destination: context,
                        });

                    Some(Instruction::Call {
                        name: target.name,
                        address: target.address,
                        arguments: registers,
                        destination: result,
                        return_bits: target.return_type.bits(),
                        convention: self.convention,
                    })
                }
                Opcode::ExitIf => Some(Instruction::ReturnIf {
                    condition: self.condition(function, a)?,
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
                            pc: self.pc,
                        })
                    } else {
                        if index + 1 != function.instructions.len() {
                            return Err(self.error("jump must be the last instruction"));
                        }

                        Some(Instruction::Jump {
                            target,
                            pc: self.pc,
                        })
                    }
                }
                opcode => {
                    return Err(self.error(format!("{opcode} lowering is not implemented yet")));
                }
            };

            self.values[index] = result;

            if let Some(lowered) = lowered {
                self.push(function, index, lowered);
            }
        }

        Ok(())
    }
}
