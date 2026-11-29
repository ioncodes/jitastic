use std::fmt;

use crate::{PhysicalRegister, RegisterSet, VirtualRegister};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Use(VirtualRegister),
    Anywhere(VirtualRegister),
    Definition(VirtualRegister),
    Reuse {
        register: VirtualRegister,
        input: usize,
    },
    FixedUse {
        register: VirtualRegister,
        physical: PhysicalRegister,
    },
    FixedDefinition {
        register: VirtualRegister,
        physical: PhysicalRegister,
    },
}

impl Operand {
    pub const fn register(self) -> VirtualRegister {
        match self {
            Self::Use(register)
            | Self::Anywhere(register)
            | Self::Definition(register)
            | Self::Reuse { register, .. }
            | Self::FixedUse { register, .. }
            | Self::FixedDefinition { register, .. } => register,
        }
    }

    pub const fn is_use(self) -> bool {
        matches!(
            self,
            Self::Use(_) | Self::Anywhere(_) | Self::FixedUse { .. }
        )
    }

    pub const fn fixed_register(self) -> Option<PhysicalRegister> {
        match self {
            Self::FixedUse { physical, .. } | Self::FixedDefinition { physical, .. } => {
                Some(physical)
            }
            _ => None,
        }
    }
}

pub trait MachineInstruction: fmt::Debug {
    fn operands(&self, visit: impl FnMut(Operand));

    fn clobbers(&self) -> RegisterSet {
        RegisterSet::empty()
    }

    /// Returns whether the emitter needs the registers live after this
    /// instruction.
    fn needs_live_registers(&self) -> bool {
        false
    }
}
