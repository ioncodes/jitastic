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
            Type::I32 | Type::F32 => 32,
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
pub struct Value(pub u32);

impl Value {
    pub const NONE: Value = Value(u32::MAX);

    pub const fn is_none(self) -> bool {
        self.0 == Value::NONE.0
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl From<Value> for InstructionId {
    fn from(value: Value) -> Self {
        Self(value.0)
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_none() {
            f.write_str("none???")
        } else {
            write!(f, "v{}", self.0)
        }
    }
}
