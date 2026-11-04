use std::fmt;
use std::ops::{BitOr, BitOrAssign};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegisterClass {
    Integer,
    Float,
}

impl RegisterClass {
    pub const ALL: [Self; 2] = [Self::Integer, Self::Float];

    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VirtualRegister(pub u32);

impl VirtualRegister {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for VirtualRegister {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhysicalRegister {
    class: RegisterClass,
    number: u8,
}

impl PhysicalRegister {
    pub const fn new(class: RegisterClass, number: u8) -> Self {
        assert!(number < 32, "physical register number must be below 32");

        Self { class, number }
    }

    pub const fn integer(number: u8) -> Self {
        Self::new(RegisterClass::Integer, number)
    }

    pub const fn float(number: u8) -> Self {
        Self::new(RegisterClass::Float, number)
    }

    pub const fn class(self) -> RegisterClass {
        self.class
    }

    pub const fn number(self) -> u8 {
        self.number
    }
}

impl fmt::Display for PhysicalRegister {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let prefix = match self.class {
            RegisterClass::Integer => "r",
            RegisterClass::Float => "f",
        };

        write!(f, "{prefix}{}", self.number)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegisterSet([u32; RegisterClass::ALL.len()]);

impl RegisterSet {
    pub const fn empty() -> Self {
        Self([0; RegisterClass::ALL.len()])
    }

    pub fn insert(&mut self, register: PhysicalRegister) {
        self.0[register.class.index()] |= 1 << register.number;
    }

    pub fn contains(self, register: PhysicalRegister) -> bool {
        self.0[register.class.index()] & (1 << register.number) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0.iter().all(|&bits| bits == 0)
    }

    pub fn iter(self) -> impl Iterator<Item = PhysicalRegister> {
        RegisterClass::ALL.into_iter().flat_map(move |class| {
            let mut bits = self.0[class.index()];

            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }

                let number = bits.trailing_zeros() as u8;
                bits &= bits - 1;

                Some(PhysicalRegister::new(class, number))
            })
        })
    }
}

impl FromIterator<PhysicalRegister> for RegisterSet {
    fn from_iter<T: IntoIterator<Item = PhysicalRegister>>(registers: T) -> Self {
        let mut set = Self::empty();

        for register in registers {
            set.insert(register);
        }

        set
    }
}

impl BitOr for RegisterSet {
    type Output = Self;

    fn bitor(mut self, other: Self) -> Self {
        self |= other;
        self
    }
}

impl BitOrAssign for RegisterSet {
    fn bitor_assign(&mut self, other: Self) {
        for (bits, other) in self.0.iter_mut().zip(other.0) {
            *bits |= other;
        }
    }
}
