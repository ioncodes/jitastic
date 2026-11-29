use std::fmt;

use jit_backend::passes::FlagInstruction;
use jit_backend::{
    BinaryOperation, CarryOperation, Comparison, FlagValue, PinnedField, Predicate, Source,
    StateStore,
};
use jit_gir::FlagCondition;
use jit_mir::{MachineInstruction, Operand, PhysicalRegister, RegisterSet, VirtualRegister};

/// Returns the AAPCS64 register that carries argument `index`.
pub(crate) fn argument_register(index: usize) -> Option<PhysicalRegister> {
    (index < 8).then(|| PhysicalRegister::integer(index as u8))
}

/// Returns the registers that an AAPCS64 call may clobber.
pub(crate) fn caller_saved() -> RegisterSet {
    let mut clobbers = RegisterSet::empty();

    for number in 0..18 {
        clobbers.insert(PhysicalRegister::integer(number));
    }

    for number in 0..32 {
        clobbers.insert(PhysicalRegister::float(number));
    }

    clobbers
}

#[derive(Clone, Debug)]
pub enum Instruction {
    Divide {
        destination: VirtualRegister,
        dividend: VirtualRegister,
        divisor: VirtualRegister,
        signed: bool,
        bits: u32,
    },
    FloatCompare {
        condition: jit_gir::FloatCondition,
        destination: VirtualRegister,
        left: VirtualRegister,
        right: VirtualRegister,
        bits: u32,
    },
    FloatMultiplyAdd {
        subtract: bool,
        destination: VirtualRegister,
        left: VirtualRegister,
        right: VirtualRegister,
        addend: VirtualRegister,
        bits: u32,
    },
    FloatUnary {
        operation: jit_gir::Opcode,
        destination: VirtualRegister,
        source: VirtualRegister,
        from: jit_gir::Type,
        to: jit_gir::Type,
    },
    FloatBinary {
        operation: jit_gir::Opcode,
        destination: VirtualRegister,
        left: VirtualRegister,
        right: VirtualRegister,
        bits: u32,
    },
    Shuffle {
        destination: VirtualRegister,
        left: VirtualRegister,
        right: VirtualRegister,
        selector: u8,
    },
    ExtractLane {
        destination: VirtualRegister,
        source: VirtualRegister,
        lane: u8,
    },
    Constant {
        destination: VirtualRegister,
        bits: u32,
        value: u64,
    },
    ContextAddress {
        destination: VirtualRegister,
    },
    LoadContext {
        destination: VirtualRegister,
        bits: u32,
        offset: i32,
    },
    StoreContext {
        source: VirtualRegister,
        bits: u32,
        offset: i32,
    },
    ExtractBits {
        destination: VirtualRegister,
        source: VirtualRegister,
        bits: u32,
        lsb: u8,
        width: u8,
    },
    InsertBits {
        destination: VirtualRegister,
        base: VirtualRegister,
        value: VirtualRegister,
        bits: u32,
        lsb: u8,
        width: u8,
    },
    StoreContextZero {
        bits: u32,
        offset: i32,
    },
    ReadPinned {
        destination: VirtualRegister,
        field: PinnedField,
    },
    WritePinned {
        source: VirtualRegister,
        field: PinnedField,
    },
    FlushPinned {
        field: PinnedField,
    },
    ReloadPinned {
        field: PinnedField,
    },
    Binary {
        operation: BinaryOperation,
        bits: u32,
        destination: VirtualRegister,
        output_flags: Option<FlagValue>,
        left: VirtualRegister,
        right: Source,
        sets_zero: bool,
    },
    Carry {
        operation: CarryOperation,
        bits: u32,
        destination: VirtualRegister,
        output_flags: Option<FlagValue>,
        left: VirtualRegister,
        right: Source,
        carry: VirtualRegister,
    },
    Compare {
        comparison: Comparison,
        destination: VirtualRegister,
    },
    TestFlags {
        flags: FlagValue,
        condition: FlagCondition,
        destination: VirtualRegister,
    },
    Select {
        bits: u32,
        destination: VirtualRegister,
        condition: Predicate,
        on_true: VirtualRegister,
        on_false: VirtualRegister,
    },
    LoadMemory {
        destination: VirtualRegister,
        address: VirtualRegister,
        size: u32,
        bits: u32,
    },
    StoreMemory {
        address: VirtualRegister,
        value: VirtualRegister,
        size: u32,
    },
    LoadDirect {
        destination: VirtualRegister,
        address: VirtualRegister,
        size: u32,
        bits: u32,
    },
    StoreDirect {
        address: VirtualRegister,
        value: VirtualRegister,
        size: u32,
    },
    StoreDirectZero {
        address: VirtualRegister,
        size: u32,
    },
    LoadHost {
        destination: VirtualRegister,
        address: VirtualRegister,
        offset: i32,
        size: u32,
        bits: u32,
    },
    StoreHost {
        address: VirtualRegister,
        offset: i32,
        value: VirtualRegister,
        size: u32,
    },
    ByteSwap {
        destination: VirtualRegister,
        source: VirtualRegister,
        size: u32,
    },
    ZeroExtend {
        destination: VirtualRegister,
        source: VirtualRegister,
        bits: u32,
    },
    SignExtend {
        destination: VirtualRegister,
        source: VirtualRegister,
        bits: u32,
        destination_bits: u32,
    },
    CountLeadingZeros {
        destination: VirtualRegister,
        source: VirtualRegister,
        bits: u32,
    },
    Call {
        name: &'static str,
        address: usize,
        arguments: Vec<VirtualRegister>,
        destination: Option<VirtualRegister>,
        return_bits: u32,
    },
    CallIf {
        condition: Predicate,
        name: &'static str,
        address: usize,
        arguments: Vec<VirtualRegister>,
        destination: Option<VirtualRegister>,
        return_bits: u32,
        stores: Vec<StateStore>,
        flushed: Vec<PinnedField>,
        reloaded: Vec<PinnedField>,
    },
    ReturnIf {
        condition: Predicate,
        stores: Vec<StateStore>,
    },
    Return,
    JumpIf {
        condition: Predicate,
        target: u64,
        stores: Vec<StateStore>,
    },
    Jump {
        target: u64,
    },
    JumpIndirect {
        target: VirtualRegister,
        bits: u32,
    },
    JumpReturn {
        target: VirtualRegister,
        bits: u32,
    },
    PushReturn {
        address: u64,
        scratch: VirtualRegister,
    },
}

impl FlagInstruction for Instruction {
    fn flags_use(&self) -> Option<FlagValue> {
        match *self {
            Self::TestFlags { flags: value, .. }
            | Self::Select {
                condition: Predicate::Flags { value, .. },
                ..
            }
            | Self::ReturnIf {
                condition: Predicate::Flags { value, .. },
                ..
            }
            | Self::CallIf {
                condition: Predicate::Flags { value, .. },
                ..
            }
            | Self::JumpIf {
                condition: Predicate::Flags { value, .. },
                ..
            } => Some(value),
            _ => None,
        }
    }

    fn preserves_flags(&self) -> bool {
        // Flag reuse may later promote add, subtract and bitwise and to their
        // flag setting forms, so those stay excluded.
        matches!(
            self,
            Self::Constant { .. }
                | Self::ContextAddress { .. }
                | Self::LoadContext { .. }
                | Self::StoreContext { .. }
                | Self::StoreContextZero { .. }
                | Self::ReadPinned { .. }
                | Self::WritePinned { .. }
                | Self::FlushPinned { .. }
                | Self::ReloadPinned { .. }
                | Self::LoadDirect { .. }
                | Self::StoreDirect { .. }
                | Self::StoreDirectZero { .. }
                | Self::ExtractBits { .. }
                | Self::InsertBits { .. }
                | Self::LoadHost { .. }
                | Self::StoreHost { .. }
                | Self::ByteSwap { .. }
                | Self::ZeroExtend { .. }
                | Self::SignExtend { .. }
                | Self::CountLeadingZeros { .. }
                | Self::ExtractLane { .. }
                | Self::Shuffle { .. }
                | Self::TestFlags {
                    flags: FlagValue::Native(_),
                    ..
                }
                | Self::Select {
                    condition: Predicate::Flags {
                        value: FlagValue::Native(_),
                        ..
                    },
                    ..
                }
                | Self::Binary {
                    operation: BinaryOperation::Or
                        | BinaryOperation::Xor
                        | BinaryOperation::Multiply
                        | BinaryOperation::ShiftLeft
                        | BinaryOperation::ShiftRightLogical
                        | BinaryOperation::ShiftRightArithmetic
                        | BinaryOperation::RotateRight,
                    output_flags: None,
                    ..
                }
        )
    }

    jit_backend::shared_flag_methods!();
}

jit_backend::impl_lower_instruction!(Instruction);

impl MachineInstruction for Instruction {
    fn operands(&self, mut visit: impl FnMut(Operand)) {
        match *self {
            Self::Divide {
                destination,
                dividend: left,
                divisor: right,
                ..
            }
            | Self::FloatCompare {
                destination,
                left,
                right,
                ..
            }
            | Self::FloatBinary {
                destination,
                left,
                right,
                ..
            }
            | Self::Shuffle {
                destination,
                left,
                right,
                ..
            } => {
                visit(Operand::Use(left));
                visit(Operand::Use(right));
                visit(Operand::Definition(destination));
            }
            Self::FloatMultiplyAdd {
                destination,
                left,
                right,
                addend,
                ..
            } => {
                visit(Operand::Use(left));
                visit(Operand::Use(right));
                visit(Operand::Use(addend));
                visit(Operand::Definition(destination));
            }
            Self::Constant { destination, .. }
            | Self::ContextAddress { destination }
            | Self::LoadContext { destination, .. }
            | Self::ReadPinned { destination, .. } => visit(Operand::Definition(destination)),
            Self::StoreContext { source, .. } | Self::WritePinned { source, .. } => {
                visit(Operand::Use(source))
            }
            Self::FlushPinned { .. }
            | Self::ReloadPinned { .. }
            | Self::StoreContextZero { .. } => {}
            Self::StoreDirectZero { address, .. } => visit(Operand::Use(address)),
            Self::InsertBits {
                destination,
                base,
                value,
                ..
            } => {
                visit(Operand::Use(base));
                visit(Operand::Use(value));
                visit(Operand::Reuse {
                    register: destination,
                    input: 0,
                });
            }
            Self::Binary {
                destination,
                output_flags,
                left,
                right,
                ..
            } => {
                visit(Operand::Use(left));

                if let Source::Register(right) = right {
                    visit(Operand::Use(right));
                }

                visit(Operand::Definition(destination));

                if let Some(FlagValue::Saved(output_flags)) = output_flags {
                    visit(Operand::Definition(output_flags));
                }
            }
            Self::Carry {
                destination,
                output_flags,
                left,
                right,
                carry,
                ..
            } => {
                visit(Operand::Use(left));

                if let Source::Register(right) = right {
                    visit(Operand::Use(right));
                }

                visit(Operand::Use(carry));
                visit(Operand::Definition(destination));

                if let Some(FlagValue::Saved(output_flags)) = output_flags {
                    visit(Operand::Definition(output_flags));
                }
            }
            Self::Compare {
                comparison,
                destination,
            } => {
                comparison.operands(&mut visit);
                visit(Operand::Definition(destination));
            }
            Self::TestFlags {
                flags, destination, ..
            } => {
                if let FlagValue::Saved(flags) = flags {
                    visit(Operand::Use(flags));
                }

                visit(Operand::Definition(destination));
            }
            Self::Select {
                destination,
                condition,
                on_true,
                on_false,
                ..
            } => {
                condition.operands(&mut visit);

                visit(Operand::Use(on_true));
                visit(Operand::Use(on_false));
                visit(Operand::Definition(destination));
            }
            Self::LoadMemory {
                destination,
                address,
                ..
            } => {
                visit(Operand::FixedUse {
                    register: address,
                    physical: argument_register(1).unwrap(),
                });
                visit(Operand::FixedDefinition {
                    register: destination,
                    physical: PhysicalRegister::integer(0),
                });
            }
            Self::StoreMemory { address, value, .. } => {
                visit(Operand::FixedUse {
                    register: address,
                    physical: argument_register(1).unwrap(),
                });
                visit(Operand::FixedUse {
                    register: value,
                    physical: argument_register(3).unwrap(),
                });
            }
            Self::LoadDirect {
                destination,
                address,
                ..
            }
            | Self::LoadHost {
                destination,
                address,
                ..
            } => {
                visit(Operand::Use(address));
                visit(Operand::Definition(destination));
            }
            Self::StoreDirect { address, value, .. } | Self::StoreHost { address, value, .. } => {
                visit(Operand::Use(address));
                visit(Operand::Use(value));
            }
            Self::FloatUnary {
                source,
                destination,
                ..
            }
            | Self::ExtractLane {
                destination,
                source,
                ..
            }
            | Self::ExtractBits {
                destination,
                source,
                ..
            }
            | Self::ByteSwap {
                destination,
                source,
                ..
            }
            | Self::ZeroExtend {
                destination,
                source,
                ..
            }
            | Self::SignExtend {
                destination,
                source,
                ..
            }
            | Self::CountLeadingZeros {
                destination,
                source,
                ..
            } => {
                visit(Operand::Use(source));
                visit(Operand::Definition(destination));
            }
            Self::Call {
                ref arguments,
                destination,
                ..
            } => {
                for (index, &register) in arguments.iter().enumerate() {
                    visit(Operand::FixedUse {
                        register,
                        physical: argument_register(index).expect("too many register arguments"),
                    });
                }

                if let Some(register) = destination {
                    visit(Operand::FixedDefinition {
                        register,
                        physical: PhysicalRegister::integer(0),
                    });
                }
            }
            Self::CallIf {
                condition,
                ref arguments,
                destination,
                ref stores,
                ..
            } => {
                condition.operands(&mut visit);

                for &register in arguments {
                    visit(Operand::Anywhere(register));
                }

                for store in stores {
                    store.operands(&mut visit);
                }

                if let Some(register) = destination {
                    visit(Operand::Definition(register));
                }
            }
            Self::ReturnIf {
                condition,
                ref stores,
            }
            | Self::JumpIf {
                condition,
                ref stores,
                ..
            } => {
                condition.operands(&mut visit);

                for store in stores {
                    store.operands(&mut visit);
                }
            }
            Self::JumpIndirect { target, .. } | Self::JumpReturn { target, .. } => {
                visit(Operand::Use(target))
            }
            Self::PushReturn { scratch, .. } => visit(Operand::Definition(scratch)),
            Self::Return | Self::Jump { .. } => {}
        }
    }

    fn clobbers(&self) -> RegisterSet {
        match self {
            Self::Call { .. } | Self::LoadMemory { .. } | Self::StoreMemory { .. } => {
                caller_saved()
            }
            _ => RegisterSet::empty(),
        }
    }

    fn needs_live_registers(&self) -> bool {
        matches!(self, Self::CallIf { .. })
    }
}

const REGISTER_NAMES: [&str; 32] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30", "sp",
];

fn write_stores(f: &mut fmt::Formatter<'_>, stores: &[StateStore]) -> fmt::Result {
    for store in stores {
        write!(f, ", {}", store.display(register_name))?;
    }

    Ok(())
}

fn register_name(register: PhysicalRegister) -> &'static str {
    REGISTER_NAMES[register.number() as usize]
}

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Divide {
                destination,
                dividend,
                divisor,
                signed,
                bits,
            } => write!(
                f,
                "{destination} = {}div{bits} {dividend}, {divisor}",
                if *signed { "s" } else { "u" }
            ),
            Self::FloatCompare {
                condition,
                destination,
                left,
                right,
                bits,
            } => write!(f, "{destination} = fcmp{bits}.{condition} {left}, {right}"),
            Self::FloatMultiplyAdd {
                destination,
                left,
                right,
                addend,
                bits,
                subtract,
            } => write!(
                f,
                "{destination} = {}{bits} {left}, {right}, {addend}",
                if *subtract { "fms" } else { "fma" }
            ),
            Self::FloatUnary {
                operation,
                destination,
                source,
                from,
                to,
            } => write!(f, "{destination} = {operation}.{from}.{to} {source}"),
            Self::FloatBinary {
                operation,
                destination,
                left,
                right,
                bits,
            } => write!(f, "{destination} = {operation}{bits} {left}, {right}"),
            Self::Shuffle {
                destination,
                left,
                right,
                selector,
            } => write!(
                f,
                "{destination} = shuffle {left}, {right}, {selector:#04x}"
            ),
            Self::ExtractLane {
                destination,
                source,
                lane,
            } => write!(f, "{destination} = extract_lane {source}, {lane}"),
            Self::Constant {
                destination,
                bits,
                value,
            } => write!(f, "{destination} = mov{bits} {value}"),
            Self::ContextAddress { destination } => write!(f, "{destination} = context_address"),
            Self::LoadContext {
                destination,
                bits,
                offset,
            } => write!(
                f,
                "{destination} = load_context{bits} [context + 0x{offset:x}]"
            ),
            Self::StoreContext {
                source,
                bits,
                offset,
            } => write!(f, "store_context{bits} [context + 0x{offset:x}], {source}"),
            Self::StoreContextZero { bits, offset } => {
                write!(f, "store_context{bits} [context + 0x{offset:x}], zero")
            }
            Self::ExtractBits {
                destination,
                source,
                bits,
                lsb,
                width,
            } => write!(f, "{destination} = ubfx{bits} {source}, {lsb}, {width}"),
            Self::InsertBits {
                destination,
                base,
                value,
                bits,
                lsb,
                width,
            } => write!(
                f,
                "{destination} = bfi{bits} {base}, {value}, {lsb}, {width}"
            ),
            Self::ReadPinned { destination, field } => write!(
                f,
                "{destination} = read_pinned{} {}",
                field.slot.bits,
                register_name(field.register)
            ),
            Self::WritePinned { source, field } => write!(
                f,
                "write_pinned{} {}, {source}",
                field.slot.bits,
                register_name(field.register)
            ),
            Self::FlushPinned { field } => write!(
                f,
                "flush_pinned{} [context + 0x{:x}], {}",
                field.slot.bits,
                field.slot.offset,
                register_name(field.register)
            ),
            Self::ReloadPinned { field } => write!(
                f,
                "reload_pinned{} {}, [context + 0x{:x}]",
                field.slot.bits,
                register_name(field.register),
                field.slot.offset
            ),
            Self::Binary {
                operation,
                bits,
                destination,
                output_flags,
                left,
                right,
                sets_zero,
            } => {
                write!(f, "{destination}")?;

                if let Some(output_flags) = output_flags {
                    write!(f, ", {output_flags}")?;
                }

                write!(f, " = {}{bits} {left}, {right}", operation.name())?;

                if *sets_zero {
                    write!(f, ", sets_zero")?;
                }

                Ok(())
            }
            Self::Carry {
                operation,
                bits,
                destination,
                output_flags,
                left,
                right,
                carry,
            } => {
                write!(f, "{destination}")?;

                if let Some(output_flags) = output_flags {
                    write!(f, ", {output_flags}")?;
                }

                write!(f, " = {}{bits} {left}, {right}, {carry}", operation.name())
            }
            Self::Compare {
                comparison,
                destination,
            } => write!(f, "{destination} = set {comparison}"),
            Self::TestFlags {
                flags,
                condition,
                destination,
            } => write!(f, "{destination} = test_flags {condition}, {flags}"),
            Self::Select {
                bits,
                destination,
                condition,
                on_true,
                on_false,
            } => write!(
                f,
                "{destination} = select{bits} {condition}, {on_true}, {on_false}"
            ),
            Self::LoadMemory {
                destination,
                address,
                size,
                bits,
            } => write!(
                f,
                "{destination}:x0 = call @memory.load{bits}(address {address}:{}, size {size})",
                register_name(argument_register(1).unwrap())
            ),
            Self::StoreMemory {
                address,
                value,
                size,
            } => write!(
                f,
                "call @memory.store(address {address}:{}, size {size}, value {value}:{})",
                register_name(argument_register(1).unwrap()),
                register_name(argument_register(3).unwrap())
            ),
            Self::LoadDirect {
                destination,
                address,
                size,
                bits,
            } => write!(
                f,
                "{destination} = load{bits} [memory + {address}], size {size}"
            ),
            Self::StoreDirect {
                address,
                value,
                size,
            } => write!(f, "store [memory + {address}], {value}, size {size}"),
            Self::StoreDirectZero { address, size } => {
                write!(f, "store [memory + {address}], zero, size {size}")
            }
            Self::LoadHost {
                destination,
                address,
                offset,
                size,
                bits,
            } => write!(
                f,
                "{destination} = load_host{bits} [{address} + {offset:#x}], size {size}"
            ),
            Self::StoreHost {
                address,
                offset,
                value,
                size,
            } => write!(
                f,
                "store_host [{address} + {offset:#x}], {value}, size {size}"
            ),
            Self::ByteSwap {
                destination,
                source,
                size,
            } => write!(f, "{destination} = bswap{} {source}", size * 8),
            Self::ZeroExtend {
                destination,
                source,
                bits,
            } => write!(f, "{destination} = zext{bits} {source}"),
            Self::SignExtend {
                destination,
                source,
                bits,
                destination_bits,
            } => write!(f, "{destination} = sext{bits}.{destination_bits} {source}"),
            Self::CountLeadingZeros {
                destination,
                source,
                bits,
            } => write!(f, "{destination} = clz{bits} {source}"),
            Self::Call {
                name,
                arguments,
                destination,
                ..
            } => {
                if let Some(destination) = destination {
                    write!(f, "{destination}:x0 = ")?;
                }

                write!(f, "call @{name}(")?;

                for (index, argument) in arguments.iter().enumerate() {
                    if index != 0 {
                        f.write_str(", ")?;
                    }

                    match argument_register(index) {
                        Some(physical) => write!(f, "{argument}:{}", register_name(physical))?,
                        None => write!(f, "{argument}:<unsupported stack argument>")?,
                    }
                }

                f.write_str(")")
            }
            Self::CallIf {
                condition,
                name,
                arguments,
                destination,
                stores,
                ..
            } => {
                if let Some(destination) = destination {
                    write!(f, "{destination} = ")?;
                }

                write!(f, "call_if {condition} @{name}(")?;

                for (index, argument) in arguments.iter().enumerate() {
                    if index != 0 {
                        f.write_str(", ")?;
                    }

                    write!(f, "{argument}")?;
                }

                f.write_str(")")?;
                write_stores(f, stores)
            }
            Self::ReturnIf { condition, stores } => {
                write!(f, "ret_if {condition}")?;
                write_stores(f, stores)
            }
            Self::Return => write!(f, "ret"),
            Self::JumpIf {
                condition,
                target,
                stores,
            } => {
                write!(f, "jump_if {condition}, 0x{target:x}")?;
                write_stores(f, stores)
            }
            Self::Jump { target, .. } => write!(f, "jump 0x{target:x}"),
            Self::JumpIndirect { target, bits } => write!(f, "jump_indirect{bits} {target}"),
            Self::JumpReturn { target, bits } => write!(f, "jump_return{bits} {target}"),
            Self::PushReturn { address, scratch } => {
                write!(f, "push_return 0x{address:x}, scratch {scratch}")
            }
        }
    }
}
