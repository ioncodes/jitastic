use std::fmt;

use crate::{
    Allocation, Edit, Location, MachineFunction, MachineInstruction, Operand, PhysicalRegister,
    RegisterSet, SpillSlot,
};

pub trait Emitter<I: MachineInstruction> {
    type Error;

    fn emit_instruction(
        &mut self,
        instruction: &I,
        registers: &[PhysicalRegister],
        locations: &[Location],
    ) -> Result<(), Self::Error>;

    fn emit_move(
        &mut self,
        from: PhysicalRegister,
        to: PhysicalRegister,
    ) -> Result<(), Self::Error>;

    fn emit_spill(&mut self, from: PhysicalRegister, slot: SpillSlot) -> Result<(), Self::Error>;

    fn emit_reload(&mut self, slot: SpillSlot, to: PhysicalRegister) -> Result<(), Self::Error>;

    /// Receives the registers live after the next instruction, called right
    /// before [`Self::emit_instruction`] for instructions that
    /// [`MachineInstruction::needs_live_registers`].
    fn live_registers(&mut self, _live: RegisterSet) {}
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmitError<E> {
    InvalidAllocation { instruction: Option<usize> },
    Backend(E),
}

impl<E: fmt::Display> fmt::Display for EmitError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAllocation {
                instruction: Some(index),
            } => write!(f, "MIR allocation does not match instruction {index}"),
            Self::InvalidAllocation { instruction: None } => {
                write!(f, "MIR allocation does not match the function")
            }
            Self::Backend(error) => write!(f, "MIR emission error: {error}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for EmitError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend(error) => Some(error),
            Self::InvalidAllocation { .. } => None,
        }
    }
}

pub fn emit<I: MachineInstruction, E: Emitter<I>>(
    function: &MachineFunction<I>,
    allocation: &Allocation,
    emitter: &mut E,
) -> Result<(), EmitError<E::Error>> {
    if function.instructions.len() != allocation.instruction_count() {
        return Err(EmitError::InvalidAllocation { instruction: None });
    }

    for (index, instruction) in function.instructions.iter().enumerate() {
        let registers = allocation.registers(index);
        let mut position = 0;
        let mut anywhere = 0;
        let mut valid = true;

        instruction.operands(|operand| {
            if matches!(operand, Operand::Anywhere(_)) {
                anywhere += 1;
                return;
            }

            let register = operand.register();
            let class = function.registers.get(register.index()).copied();

            valid &= registers.get(position).is_some_and(|&physical| {
                class == Some(physical.class())
                    && operand
                        .fixed_register()
                        .is_none_or(|fixed| fixed == physical)
                    && match operand {
                        Operand::Reuse { input, .. } => {
                            input < position && registers.get(input) == Some(&physical)
                        }
                        _ => true,
                    }
            });

            position += 1;
        });

        if !valid || position != registers.len() || anywhere != allocation.locations(index).len() {
            return Err(EmitError::InvalidAllocation {
                instruction: Some(index),
            });
        }
    }

    for (index, instruction) in function.instructions.iter().enumerate() {
        for &edit in allocation.edits(index) {
            match edit {
                Edit::Move { from, to } => emitter.emit_move(from, to),
                Edit::Spill { from, slot } => emitter.emit_spill(from, slot),
                Edit::Reload { slot, to } => emitter.emit_reload(slot, to),
            }
            .map_err(EmitError::Backend)?;
        }

        if instruction.needs_live_registers() {
            emitter.live_registers(allocation.live_registers(index));
        }

        emitter
            .emit_instruction(
                instruction,
                allocation.registers(index),
                allocation.locations(index),
            )
            .map_err(EmitError::Backend)?;
    }

    Ok(())
}
