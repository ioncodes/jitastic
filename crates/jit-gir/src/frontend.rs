use std::fmt::Debug;
use std::hash::Hash;

use crate::{FunctionBuilder, Guest};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CodeDependency(pub u64);

pub trait GuestMem {
    fn read(&self, address: u64, buffer: &mut [u8]) -> bool;

    fn code_dependencies(&self, _address: u64, _length: usize, _output: &mut Vec<CodeDependency>) {}
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryRegion<'a> {
    pub base: u64,
    pub bytes: &'a [u8],
}

impl GuestMem for MemoryRegion<'_> {
    fn read(&self, address: u64, buffer: &mut [u8]) -> bool {
        if !buffer.is_empty() && address.checked_add(buffer.len() as u64 - 1).is_none() {
            return false;
        }

        let Some(offset) = address.checked_sub(self.base) else {
            return false;
        };

        let Ok(offset) = usize::try_from(offset) else {
            return false;
        };

        let Some(end) = offset.checked_add(buffer.len()) else {
            return false;
        };

        let Some(bytes) = self.bytes.get(offset..end) else {
            return false;
        };

        buffer.copy_from_slice(bytes);
        true
    }
}

pub trait Location: Copy + Eq + Hash + Debug {
    fn key(self) -> u64;

    fn from_key(key: u64) -> Self;
}

impl Location for u64 {
    fn key(self) -> u64 {
        self
    }

    fn from_key(key: u64) -> Self {
        key
    }
}

pub trait Frontend {
    type State;
    type Location: Location;
    type Decoded;

    fn guest(&self) -> &Guest;

    fn decode(&self, memory: &dyn GuestMem, at: Self::Location) -> Option<Self::Decoded>;

    fn next(&self, at: Self::Location, instruction: &Self::Decoded) -> Option<Self::Location>;

    fn ends_block(&self, instruction: &Self::Decoded) -> bool;

    fn begin_block(&mut self, _builder: &mut FunctionBuilder, _at: Self::Location) {}

    fn translate(
        &mut self,
        builder: &mut FunctionBuilder,
        instruction: &Self::Decoded,
        at: Self::Location,
    );

    fn finish_block(&mut self, builder: &mut FunctionBuilder, next: Self::Location);

    fn write_location(&self, state: &mut Self::State, at: Self::Location);
}
