use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Type {
    Void,
    Bool,
    I8,
    I16,
    I32,
    I64,
    F8,
    F16,
    F32,
    F64,
    Flags,
}

impl Type {
    pub const fn name(self) -> &'static str {
        match self {
            Type::Void => "void",
            Type::Bool => "bool",
            Type::I8 => "i8",
            Type::I16 => "i16",
            Type::I32 => "i32",
            Type::I64 => "i64",
            Type::F8 => "f8",
            Type::F16 => "f16",
            Type::F32 => "f32",
            Type::F64 => "f64",
            Type::Flags => "flags",
        }
    }

    pub const fn is_int(self) -> bool {
        matches!(self, Type::I8 | Type::I16 | Type::I32 | Type::I64)
    }

    pub const fn is_int_or_bool(self) -> bool {
        self.is_int() || matches!(self, Type::Bool)
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Type::F8 | Type::F16 | Type::F32 | Type::F64)
    }

    pub const fn bits(self) -> u32 {
        match self {
            Type::Void => 0,
            Type::Bool => 1,
            Type::I8 | Type::F8 => 8,
            Type::I16 | Type::F16 => 16,
            Type::I32 | Type::F32 | Type::Flags => 32,
            Type::I64 | Type::F64 => 64,
        }
    }

    pub const fn mask(self) -> u64 {
        match self.bits() {
            0 => 0,
            bits => u64::MAX >> (64 - bits),
        }
    }

    pub const fn is_valid_access_size(self, size: u32) -> bool {
        matches!(size, 1 | 2 | 4 | 8) && size * 8 <= self.bits()
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstructionId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostFunctionId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Value {
    Result(InstructionId),
    Flags(InstructionId),
}

impl Value {
    pub const NONE: Value = Value::Result(InstructionId(u32::MAX));

    pub const fn is_none(self) -> bool {
        matches!(self, Self::Result(InstructionId(u32::MAX)))
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Result(id) | Self::Flags(id) => id.0 as usize,
        }
    }
}

impl From<Value> for InstructionId {
    fn from(value: Value) -> Self {
        match value {
            Value::Result(id) | Value::Flags(id) => id,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_none() {
            f.write_str("none???")
        } else {
            match self {
                Self::Result(id) => write!(f, "v{}", id.0),
                Self::Flags(id) => write!(f, "f{}", id.0),
            }
        }
    }
}
