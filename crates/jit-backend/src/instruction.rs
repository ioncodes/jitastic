use std::fmt;

use jit_gir::{Condition, FlagCondition};
use jit_mir::{Operand, PhysicalRegister, VirtualRegister};

#[derive(Clone, Copy, Debug)]
pub enum BinaryOperation {
    Add,
    Subtract,
    And,
    Or,
    Xor,
    Multiply,
    ShiftLeft,
    ShiftRightLogical,
    ShiftRightArithmetic,
    RotateRight,
}

impl BinaryOperation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "sub",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Multiply => "imul",
            Self::ShiftLeft => "shl",
            Self::ShiftRightLogical => "lshr",
            Self::ShiftRightArithmetic => "ashr",
            Self::RotateRight => "rotr",
        }
    }

    pub fn is_shift(self) -> bool {
        matches!(
            self,
            Self::ShiftLeft
                | Self::ShiftRightLogical
                | Self::ShiftRightArithmetic
                | Self::RotateRight
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub enum CarryOperation {
    Add,
    Subtract,
}

impl CarryOperation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "adc",
            Self::Subtract => "sbc",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlagValue {
    Saved(VirtualRegister),
    Native(VirtualRegister),
}

impl fmt::Display for FlagValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Saved(register) => register.fmt(f),
            Self::Native(register) => write!(f, "flags({register})"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Register(VirtualRegister),
    Immediate(i32),
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Register(register) => write!(f, "{register}"),
            Self::Immediate(immediate) => write!(f, "{immediate}"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Comparison {
    pub condition: Condition,
    pub bits: u32,
    pub left: VirtualRegister,
    pub right: Source,
    pub reuse_flags: bool,
}

impl Comparison {
    pub fn operands(&self, visit: &mut impl FnMut(Operand)) -> usize {
        if self.reuse_flags {
            return 0;
        }

        visit(Operand::Use(self.left));

        match self.right {
            Source::Register(register) => {
                visit(Operand::Use(register));
                2
            }
            Source::Immediate(_) => 1,
        }
    }
}

impl fmt::Display for Comparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            condition,
            bits,
            left,
            right,
            reuse_flags,
        } = self;

        let operation = if *reuse_flags { "reuse_cmp" } else { "cmp" };
        write!(f, "{operation}{bits}.{condition} {left}, {right}")
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Predicate {
    Compare(Comparison),
    Flags {
        value: FlagValue,
        condition: FlagCondition,
    },
}

impl Predicate {
    pub fn operands(&self, visit: &mut impl FnMut(Operand)) -> usize {
        match *self {
            Self::Compare(comparison) => comparison.operands(visit),
            Self::Flags {
                value: FlagValue::Saved(register),
                ..
            } => {
                visit(Operand::Use(register));
                1
            }
            Self::Flags {
                value: FlagValue::Native(_),
                ..
            } => 0,
        }
    }
}

impl fmt::Display for Predicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compare(comparison) => comparison.fmt(f),
            Self::Flags { value, condition } => write!(f, "{value}.{condition}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSlot {
    pub offset: i32,
    pub bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedField {
    pub slot: ContextSlot,
    pub register: PhysicalRegister,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateField {
    Context(ContextSlot),
    Pinned(PinnedField),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreValue {
    Register(VirtualRegister),
    Constant(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateStore {
    pub field: StateField,
    pub value: StoreValue,
}

impl StateStore {
    pub fn operands(&self, visit: &mut impl FnMut(Operand)) {
        if let StoreValue::Register(register) = self.value {
            visit(Operand::Anywhere(register));
        }
    }

    /// Formats the store with the given names for pinned host registers.
    pub fn display(
        &self,
        register_name: fn(PhysicalRegister) -> &'static str,
    ) -> impl fmt::Display {
        DisplayStore {
            store: *self,
            register_name,
        }
    }
}

struct DisplayStore {
    store: StateStore,
    register_name: fn(PhysicalRegister) -> &'static str,
}

impl fmt::Display for DisplayStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.store.field {
            StateField::Context(slot) => write!(f, "[context + {}].{}", slot.offset, slot.bits)?,
            StateField::Pinned(field) => f.write_str((self.register_name)(field.register))?,
        }

        match self.store.value {
            StoreValue::Register(register) => write!(f, " = {register}"),
            StoreValue::Constant(value) => write!(f, " = 0x{value:x}"),
        }
    }
}
