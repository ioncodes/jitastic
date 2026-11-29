//! Flag passes that only depend on how instructions produce and consume
//! flags, shared by every backend.

mod forward_flags;
mod schedule_flags;

use jit_mir::MachineInstruction;

use crate::{Comparison, FlagValue};

pub use forward_flags::run as forward_flags;
pub use schedule_flags::run as schedule_flags;

/// How a machine instruction interacts with the host flags.
pub trait FlagInstruction: MachineInstruction {
    /// Returns the flags this instruction consumes.
    fn flags_use(&self) -> Option<FlagValue>;

    /// Returns whether the host flags survive this instruction.
    fn preserves_flags(&self) -> bool;

    /// Returns the flag output of an arithmetic instruction, or `None` for
    /// instructions that are not arithmetic.
    fn arithmetic_flags(&self) -> Option<Option<FlagValue>>;

    /// Returns the flags a flag test reads, or `None` if this is no flag test.
    fn tested_flags(&self) -> Option<FlagValue>;

    /// Returns the comparison of an instruction predicated on one.
    fn comparison(&self) -> Option<Comparison>;

    /// Returns whether this is a conditional exit that ends a flags range.
    fn is_conditional_exit(&self) -> bool;

    /// Returns the flag operand that forwarding may rewrite in place.
    fn forwardable_flags(&mut self) -> Option<&mut FlagValue>;

    /// Returns whether scheduling may move this instruction.
    fn is_movable(&self) -> bool;
}

/// Implements the [`FlagInstruction`] methods that only depend on the
/// instruction variants every backend shares.
///
/// Invoke it inside `impl FlagInstruction for Instruction` next to the backend
/// specific `flags_use` and `preserves_flags`.
#[macro_export]
macro_rules! shared_flag_methods {
    () => {
        fn arithmetic_flags(&self) -> Option<Option<$crate::FlagValue>> {
            match *self {
                Self::Binary { output_flags, .. } | Self::Carry { output_flags, .. } => {
                    Some(output_flags)
                }
                _ => None,
            }
        }

        fn tested_flags(&self) -> Option<$crate::FlagValue> {
            match *self {
                Self::TestFlags { flags, .. } => Some(flags),
                _ => None,
            }
        }

        fn comparison(&self) -> Option<$crate::Comparison> {
            match *self {
                Self::Compare { comparison, .. }
                | Self::Select {
                    condition: $crate::Predicate::Compare(comparison),
                    ..
                }
                | Self::JumpIf {
                    condition: $crate::Predicate::Compare(comparison),
                    ..
                }
                | Self::ReturnIf {
                    condition: $crate::Predicate::Compare(comparison),
                    ..
                } => Some(comparison),
                _ => None,
            }
        }

        fn is_conditional_exit(&self) -> bool {
            matches!(self, Self::ReturnIf { .. } | Self::JumpIf { .. })
        }

        fn forwardable_flags(&mut self) -> Option<&mut $crate::FlagValue> {
            match self {
                Self::Binary {
                    output_flags: Some(value),
                    ..
                }
                | Self::Carry {
                    output_flags: Some(value),
                    ..
                }
                | Self::TestFlags { flags: value, .. }
                | Self::Select {
                    condition: $crate::Predicate::Flags { value, .. },
                    ..
                }
                | Self::ReturnIf {
                    condition: $crate::Predicate::Flags { value, .. },
                    ..
                }
                | Self::JumpIf {
                    condition: $crate::Predicate::Flags { value, .. },
                    ..
                } => Some(value),
                _ => None,
            }
        }

        fn is_movable(&self) -> bool {
            matches!(
                self,
                Self::Constant { .. }
                    | Self::LoadContext { .. }
                    | Self::ContextAddress { .. }
                    | Self::Binary {
                        output_flags: None | Some($crate::FlagValue::Saved(_)),
                        ..
                    }
                    | Self::Carry {
                        output_flags: None | Some($crate::FlagValue::Saved(_)),
                        ..
                    }
                    | Self::Compare { .. }
                    | Self::TestFlags {
                        flags: $crate::FlagValue::Saved(_),
                        ..
                    }
                    | Self::Select {
                        condition: $crate::Predicate::Compare(_),
                        ..
                    }
                    | Self::ByteSwap { .. }
                    | Self::ZeroExtend { .. }
                    | Self::SignExtend { .. }
            )
        }
    };
}

/// Implements `LowerInstruction` for an
/// instruction enum with the shared constant, compare and pinned variants.
#[macro_export]
macro_rules! impl_lower_instruction {
    ($instruction:ty) => {
        impl $crate::lower::LowerInstruction for $instruction {
            fn constant(
                destination: $crate::__mir::VirtualRegister,
                bits: u32,
                value: u64,
            ) -> Self {
                Self::Constant {
                    destination,
                    bits,
                    value,
                }
            }

            fn compare(
                comparison: $crate::Comparison,
                destination: $crate::__mir::VirtualRegister,
            ) -> Self {
                Self::Compare {
                    comparison,
                    destination,
                }
            }

            fn read_pinned(
                destination: $crate::__mir::VirtualRegister,
                field: $crate::PinnedField,
            ) -> Self {
                Self::ReadPinned { destination, field }
            }

            fn flush_pinned(field: $crate::PinnedField) -> Self {
                Self::FlushPinned { field }
            }

            fn reload_pinned(field: $crate::PinnedField) -> Self {
                Self::ReloadPinned { field }
            }
        }
    };
}
