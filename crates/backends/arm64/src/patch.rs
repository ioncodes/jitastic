use std::io;

use jit_mir::PhysicalRegister;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchError {
    MissingTrampoline,
    TrampolineOutOfRange,
    StubFailed,
    WriteFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultError {
    NotFastmem,
    AddressOutsideFastmem,
    MissingBlock,
    MissingPatchSite,
    Patch(PatchError),
}

impl From<io::Error> for FaultError {
    fn from(_: io::Error) -> Self {
        Self::Patch(PatchError::WriteFailed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultResult {
    Handled,
    Redirect {
        target: *const u8,
        return_address: *const u8,
    },
    NotOurs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultStatistics {
    pub redirected: u64,
    pub patched_calls: u64,
    pub stubs: u64,
    pub stub_calls: u64,
}

pub struct PatchSite {
    pub offset: usize,
    pub continuation_offset: usize,
    pub size: u32,
    pub address_register: PhysicalRegister,
    pub kind: PatchKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PatchKind {
    Load { destination: PhysicalRegister },
    Store { source: PhysicalRegister },
    Compare,
}
