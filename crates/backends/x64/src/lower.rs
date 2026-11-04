use std::fmt;

use jit_gir::{
    Condition, Function, GuestLayout, HostFunctions, InstructionId, Opcode, Type, Value,
};
use jit_mir::{MachineFunction, RegisterClass, VirtualRegister};

use crate::{BinaryOperation, CallingConvention, Instruction};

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
    function: MachineFunction<Instruction>,
    values: Vec<Option<VirtualRegister>>,
    current: usize,
}

impl Default for Lowerer {
    fn default() -> Self {
        Self::new(CallingConvention::native())
    }
}

impl Lowerer {
    pub fn new(convention: CallingConvention) -> Self {
        Self {
            convention,
            function: MachineFunction::default(),
            values: Vec::new(),
            current: 0,
        }
    }

    pub fn lower(
        &mut self,
        function: &Function,
        layout: &GuestLayout,
        host: &HostFunctions,
    ) -> Result<&MachineFunction<Instruction>, LowerError> {
        self.function.clear();
        self.values.clear();
        self.values.resize(function.instructions.len(), None);

        self.lower_inner(function, layout, host)
            .inspect_err(|_| self.function.clear())?;

        Ok(&self.function)
    }

    fn error(&self, message: impl Into<String>) -> LowerError {
        LowerError {
            instruction: self.current,
            message: message.into(),
        }
    }

    fn register(&self, value: Value) -> Result<VirtualRegister, LowerError> {
        match self.values.get(value.index()) {
            Some(&Some(register)) => Ok(register),
            _ => Err(self.error(format!("{value} is not defined before use"))),
        }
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

    fn lower_inner(
        &mut self,
        function: &Function,
        layout: &GuestLayout,
        host: &HostFunctions,
    ) -> Result<(), LowerError> {
        self.function.name.clone_from(&function.name);
        self.function.comment.clone_from(&function.comment);

        self.current = function.instructions.len().saturating_sub(1);

        if !function.is_terminated() {
            return Err(self.error("function must end in exit"));
        }

        for (index, instruction) in function.instructions.iter().enumerate() {
            self.current = index;

            let result = if instruction.has_result() {
                self.bits(instruction.ty)?;
                Some(self.new_register())
            } else {
                None
            };

            let destination = || result.ok_or_else(|| self.error("instruction needs a result"));
            let [a, b] = instruction.args;

            let lowered = match instruction.opcode {
                Opcode::Iconst => {
                    let value = if instruction.ty == Type::I64 {
                        let Some(&value) = function.consts.get(instruction.imm as usize) else {
                            return Err(self.error("constant index out of range"));
                        };

                        value
                    } else {
                        u64::from(instruction.imm)
                    };

                    Instruction::Constant {
                        destination: destination()?,
                        bits: self.bits(instruction.ty)?,
                        value: value & instruction.ty.mask(),
                    }
                }
                Opcode::GetState | Opcode::SetState => {
                    let Some(slot) = layout.slots.get(instruction.imm as usize) else {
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

                        Instruction::LoadContext {
                            destination: destination()?,
                            bits,
                            offset,
                        }
                    } else {
                        if self.value_type(function, a)? != slot.ty {
                            return Err(self.error("set_state type mismatch"));
                        }

                        Instruction::StoreContext {
                            source: self.register(a)?,
                            bits,
                            offset,
                        }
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

                    Instruction::Binary {
                        operation,
                        bits: self.bits(instruction.ty)?,
                        destination: destination()?,
                        left: self.register(a)?,
                        right: self.register(b)?,
                    }
                }
                Opcode::Icmp => {
                    let left_type = self.value_type(function, a)?;
                    let right_type = self.value_type(function, b)?;

                    if instruction.ty != Type::Bool || left_type != right_type {
                        return Err(self.error("comparison type mismatch"));
                    }

                    let condition = Condition::try_from(instruction.imm)
                        .map_err(|_| self.error("invalid comparison condition"))?;

                    let signed = matches!(
                        condition,
                        Condition::Slt | Condition::Sle | Condition::Sgt | Condition::Sge
                    );

                    if left_type == Type::Bool && signed {
                        return Err(self.error("signed boolean comparisons are not supported"));
                    }

                    Instruction::Compare {
                        condition,
                        bits: self.bits(left_type)?,
                        destination: destination()?,
                        left: self.register(a)?,
                        right: self.register(b)?,
                    }
                }
                Opcode::Select => {
                    let condition = instruction.select_cond();

                    if self.value_type(function, condition)? != Type::Bool
                        || self.value_type(function, a)? != instruction.ty
                        || self.value_type(function, b)? != instruction.ty
                    {
                        return Err(self.error("select type mismatch"));
                    }

                    Instruction::Select {
                        bits: self.bits(instruction.ty)?,
                        destination: destination()?,
                        condition: self.register(condition)?,
                        on_true: self.register(a)?,
                        on_false: self.register(b)?,
                    }
                }
                Opcode::Load | Opcode::Store => {
                    if !matches!(self.value_type(function, a)?, Type::I32 | Type::I64) {
                        return Err(self.error("unsupported memory address type"));
                    }

                    let ty = if instruction.opcode == Opcode::Load {
                        instruction.ty
                    } else {
                        self.value_type(function, b)?
                    };

                    let bits = self.bits(ty)?;

                    if !ty.is_valid_access_size(instruction.imm) {
                        return Err(self.error("invalid memory access size"));
                    }

                    if instruction.opcode == Opcode::Load {
                        Instruction::LoadMemory {
                            destination: destination()?,
                            address: self.register(a)?,
                            size: instruction.imm,
                            bits,
                            convention: self.convention,
                        }
                    } else {
                        Instruction::StoreMemory {
                            address: self.register(a)?,
                            value: self.register(b)?,
                            size: instruction.imm,
                            convention: self.convention,
                        }
                    }
                }
                Opcode::Call => {
                    let Some(call) = function.calls.get(instruction.imm as usize) else {
                        return Err(self.error("call index out of range"));
                    };

                    let Some(target) = host.get(call.function) else {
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
                    let mut registers = vec![context];

                    for (&argument, &ty) in arguments.iter().zip(&target.parameters) {
                        let supported = matches!(ty, Type::I32 | Type::I64);

                        if !supported || self.value_type(function, argument)? != ty {
                            return Err(self.error("unsupported or mismatched host argument type"));
                        }

                        registers.push(self.register(argument)?);
                    }

                    self.function
                        .instructions
                        .push(Instruction::ContextAddress {
                            destination: context,
                        });

                    Instruction::Call {
                        name: target.name,
                        address: target.address,
                        arguments: registers,
                        destination: result,
                        return_bits: target.return_type.bits(),
                        convention: self.convention,
                    }
                }
                Opcode::ExitIf => {
                    if self.value_type(function, a)? != Type::Bool {
                        return Err(self.error("exit condition must be boolean"));
                    }

                    Instruction::ReturnIf {
                        condition: self.register(a)?,
                    }
                }
                Opcode::Exit => {
                    if index + 1 != function.instructions.len() {
                        return Err(self.error("exit must be the last instruction"));
                    }

                    Instruction::Return
                }
                opcode => {
                    return Err(self.error(format!("{opcode} lowering is not implemented yet")));
                }
            };

            let machine_index = self.function.instructions.len() as u32;

            self.function.instructions.push(lowered);
            self.values[index] = result;

            let comment = function
                .instruction_comments
                .get(&InstructionId(index as u32));

            if let Some(comment) = comment {
                self.function
                    .instruction_comments
                    .insert(machine_index, comment.clone());
            }
        }

        Ok(())
    }
}
