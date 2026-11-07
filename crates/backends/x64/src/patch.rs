use jit_mir::PhysicalRegister;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchError {
    MissingTrampoline,
    TrampolineOutOfRange,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultResult {
    Handled,
    NotOurs,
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
