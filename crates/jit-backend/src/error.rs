use std::fmt;

use jit_gir::{Opcode, Type, Value};
use jit_mir::EmitError;

/// An operation whose operand width or size the assembler rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Arithmetic,
    ByteSwap,
    Comparison,
    Constant,
    ContextAccess,
    ContextLoad,
    ContextStore,
    Count,
    Division,
    FloatAccess,
    FloatComparison,
    FloatLoad,
    FloatStateStore,
    FloatStore,
    FloatingPoint,
    Fma,
    HostAccess,
    MemoryAccess,
    MemoryComparison,
    MemoryLoad,
    PinnedField,
    Select,
    SignExtension,
    StateStore,
    ZeroExtension,
}

impl Operation {
    fn name(self) -> &'static str {
        match self {
            Self::Arithmetic => "arithmetic",
            Self::ByteSwap => "byte swap",
            Self::Comparison => "comparison",
            Self::Constant => "constant",
            Self::ContextAccess => "context access",
            Self::ContextLoad => "context load",
            Self::ContextStore => "context store",
            Self::Count => "count",
            Self::Division => "division",
            Self::FloatAccess => "float access",
            Self::FloatComparison => "floating point comparison",
            Self::FloatLoad => "floating point load",
            Self::FloatStateStore => "floating point state store",
            Self::FloatStore => "floating point store",
            Self::FloatingPoint => "floating point",
            Self::Fma => "fma",
            Self::HostAccess => "host access",
            Self::MemoryAccess => "memory access",
            Self::MemoryComparison => "memory comparison",
            Self::MemoryLoad => "memory load",
            Self::PinnedField => "pinned field",
            Self::Select => "select",
            Self::SignExtension => "sign extension",
            Self::StateStore => "state store",
            Self::ZeroExtension => "zero extension",
        }
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A code feature that only exists in linked blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkedFeature {
    ExitStubs,
    Jumps,
    IndirectJumps,
    ReturnStackPushes,
}

impl fmt::Display for LinkedFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ExitStubs => "exit stubs",
            Self::Jumps => "jumps",
            Self::IndirectJumps => "indirect jumps",
            Self::ReturnStackPushes => "return stack pushes",
        })
    }
}

/// A failure to encode lowered and allocated code into machine code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssemblyError {
    UnsupportedWidth(Operation),
    InvalidWidth(Operation),
    InvalidSize(Operation),
    RequiresLinking(LinkedFeature),
    ReservedRegister,
    RegisterClassMismatch,
    SpillSlotOutOfRange,
    LinkedFrameOverflow,
    StackProbe,
    UnsupportedFloatOperation,
    UnsupportedMemoryComparison,
    InvalidHostCall,
    TooManyHostArguments,
    MissingStoreLocation,
    UnusedStoreLocation,
    TrampolineRegister,
    IndirectJumpScratch,
    BranchOutOfRange,
    SuccessorStub,
    InvalidAllocation(Option<usize>),
    /// The underlying instruction encoder failed with the given message.
    Encoder(String),
}

impl fmt::Display for AssemblyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedWidth(operation) => write!(f, "unsupported {operation} width"),
            Self::InvalidWidth(operation) => write!(f, "invalid {operation} width"),
            Self::InvalidSize(operation) => write!(f, "invalid {operation} size"),
            Self::RequiresLinking(feature) => write!(f, "{feature} require linked code"),
            Self::ReservedRegister => f.write_str("reserved or unsupported physical register"),
            Self::RegisterClassMismatch => f.write_str("register move class mismatch"),
            Self::SpillSlotOutOfRange => f.write_str("spill slot out of range"),
            Self::LinkedFrameOverflow => f.write_str("linked spills exceed the shared frame"),
            Self::StackProbe => {
                f.write_str("stack frames requiring stack probes are not supported yet")
            }
            Self::UnsupportedFloatOperation => f.write_str("unsupported floating point operation"),
            Self::UnsupportedMemoryComparison => f.write_str("unsupported memory comparison"),
            Self::InvalidHostCall => f.write_str("invalid host call"),
            Self::TooManyHostArguments => f.write_str("too many host call arguments"),
            Self::MissingStoreLocation => f.write_str("missing state store location"),
            Self::UnusedStoreLocation => f.write_str("unused state store location"),
            Self::TrampolineRegister => f.write_str("unsupported trampoline register"),
            Self::IndirectJumpScratch => {
                f.write_str("not enough scratch registers for an indirect jump")
            }
            Self::BranchOutOfRange => f.write_str("branch target is out of range"),
            Self::SuccessorStub => f.write_str("successor stub lost its target"),
            Self::InvalidAllocation(Some(index)) => {
                write!(f, "MIR allocation does not match instruction {index}")
            }
            Self::InvalidAllocation(None) => {
                f.write_str("MIR allocation does not match the function")
            }
            Self::Encoder(message) => write!(f, "encoder error: {message}"),
        }
    }
}

impl std::error::Error for AssemblyError {}

impl From<EmitError<AssemblyError>> for AssemblyError {
    fn from(error: EmitError<AssemblyError>) -> Self {
        match error {
            EmitError::InvalidAllocation { instruction } => Self::InvalidAllocation(instruction),
            EmitError::Backend(error) => error,
        }
    }
}

/// The kind of condition a lowering failed to decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionKind {
    Comparison,
    Flag,
    FloatingPoint,
}

impl fmt::Display for ConditionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Comparison => "comparison",
            Self::Flag => "flag",
            Self::FloatingPoint => "floating point",
        })
    }
}

/// An index operand that a lowering found out of range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandIndex {
    Constant,
    Slot,
    Call,
    CallArguments,
    JumpTarget,
    ReturnAddress,
}

impl fmt::Display for OperandIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Constant => "constant index",
            Self::Slot => "slot index",
            Self::Call => "call index",
            Self::CallArguments => "call arguments",
            Self::JumpTarget => "jump target index",
            Self::ReturnAddress => "return address index",
        })
    }
}

/// What a lowering rejected in a GIR function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowerErrorKind {
    Undefined(Value),
    UndefinedFlags,
    InvalidValue(Value),
    UnsupportedType(Type),
    TypeMismatch(Opcode),
    WidthMismatch(Opcode),
    IntegerOperand(Opcode),
    ProducesValue(Opcode),
    NotLast(Opcode),
    OutOfRange(OperandIndex),
    InvalidCondition(ConditionKind),
    MissingCpuFeature(&'static str),
    Unterminated,
    NonBooleanCondition,
    ContextOffset,
    StoreWithoutConsumer,
    StoreConditionMismatch,
    StoreConditionsDiffer,
    BooleanArithmetic,
    ShuffleLanes,
    ShuffleSelector,
    LaneExtraction,
    SignExtension,
    SignedBooleanComparison,
    ByteSwapWidth,
    StackArguments,
    UnknownHostFunction,
    HostSignature,
    HostReturnType,
    HostArgumentType,
    HostMemoryAccess,
    MemoryNotConfigured,
    MemoryAccessSize,
    MemoryAddressType,
    IndirectJumpTarget,
}

impl fmt::Display for LowerErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undefined(value) => write!(f, "{value} is not defined before use"),
            Self::UndefinedFlags => f.write_str("flags result is not defined"),
            Self::InvalidValue(value) => write!(f, "invalid value {value}"),
            Self::UnsupportedType(ty) => write!(f, "unsupported type {ty}"),
            Self::TypeMismatch(opcode) => write!(f, "{opcode} type mismatch"),
            Self::WidthMismatch(opcode) => write!(f, "{opcode} width mismatch"),
            Self::IntegerOperand(opcode) => {
                write!(f, "{opcode} lowering requires an integer operand")
            }
            Self::ProducesValue(opcode) => write!(f, "{opcode} cannot produce a value"),
            Self::NotLast(opcode) => write!(f, "{opcode} must be the last instruction"),
            Self::OutOfRange(index) => write!(f, "{index} out of range"),
            Self::InvalidCondition(kind) => write!(f, "invalid {kind} condition"),
            Self::MissingCpuFeature(feature) => {
                write!(f, "lowering requires the {feature} CPU feature")
            }
            Self::Unterminated => f.write_str("function must end in exit or jump"),
            Self::NonBooleanCondition => f.write_str("condition must be boolean"),
            Self::ContextOffset => f.write_str("context offset exceeds signed displacement"),
            Self::StoreWithoutConsumer => {
                f.write_str("set_state_if must precede a conditional call or exit")
            }
            Self::StoreConditionMismatch => {
                f.write_str("set_state_if condition differs from its conditional instruction")
            }
            Self::StoreConditionsDiffer => f.write_str("set_state_if conditions differ"),
            Self::BooleanArithmetic => f.write_str("boolean arithmetic is unsupported"),
            Self::ShuffleLanes => f.write_str("shuffle operands must hold f32 lanes"),
            Self::ShuffleSelector => f.write_str("invalid shuffle selector"),
            Self::LaneExtraction => f.write_str("invalid lane extraction"),
            Self::SignExtension => f.write_str("invalid in-register sign extension"),
            Self::SignedBooleanComparison => {
                f.write_str("signed boolean comparisons are not supported")
            }
            Self::ByteSwapWidth => f.write_str("unsupported byte swap width"),
            Self::StackArguments => f.write_str("calls with stack arguments are not supported yet"),
            Self::UnknownHostFunction => f.write_str("unknown host function"),
            Self::HostSignature => f.write_str("host call signature mismatch"),
            Self::HostReturnType => f.write_str("unsupported host return type"),
            Self::HostArgumentType => f.write_str("unsupported or mismatched host argument type"),
            Self::HostMemoryAccess => f.write_str("invalid host memory access"),
            Self::MemoryNotConfigured => f.write_str("guest memory is not configured"),
            Self::MemoryAccessSize => f.write_str("invalid memory access size"),
            Self::MemoryAddressType => f.write_str("unsupported memory address type"),
            Self::IndirectJumpTarget => {
                f.write_str("indirect jump target must be an integer address")
            }
        }
    }
}

/// A GIR instruction the backend could not lower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowerError {
    /// Name of the backend that failed.
    pub isa: &'static str,
    /// Index of the offending instruction in the function.
    pub instruction: usize,
    pub kind: LowerErrorKind,
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} lowering error at instruction {}: {}",
            self.isa, self.instruction, self.kind
        )
    }
}

impl std::error::Error for LowerError {}
