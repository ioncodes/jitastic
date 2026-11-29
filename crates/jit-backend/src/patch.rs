use std::io;

use jit_mir::PhysicalRegister;

/// Why rewriting a faulting fastmem access failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchError {
    MissingTrampoline,
    /// The slow path is too far away for a direct branch from the access.
    TrampolineOutOfRange,
    StubFailed,
    WriteFailed,
}

/// Why a fault could not be handled.
///
/// The faulting thread cannot be resumed after any of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultError {
    /// The code was not compiled with fastmem access, or no `Fastmem` memory was given.
    NotFastmem,
    /// The faulting data address lies outside the fastmem buffer.
    AddressOutsideFastmem,
    /// The instruction lies in the code arena but in no cached block or fault stub.
    MissingBlock,
    /// The instruction lies in a block but is not a guest memory access.
    MissingPatchSite,
    Patch(PatchError),
}

impl From<io::Error> for FaultError {
    fn from(_: io::Error) -> Self {
        Self::Patch(PatchError::WriteFailed)
    }
}

/// What the fault handler must do with the faulting thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, u32)]
pub enum FaultResult {
    /// The access was rewritten. Resume the thread unchanged to retry it.
    Handled,
    /// Resume the thread at `target` with `return_address` as its return address.
    ///
    /// On x86-64 push `return_address` onto the stack. On AArch64 write it to the link register.
    Redirect {
        target: *const u8,
        return_address: *const u8,
    },
    /// The fault did not come from generated code. Pass it on to the next handler.
    NotOurs,
}

/// Counts of the faults a [`Jit`](crate::Jit) handled since it was created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct FaultStatistics {
    /// Faults sent to the callbacks without rewriting the access.
    pub redirected: u64,
    pub patched_calls: u64,
    /// Accesses rewritten to jump to a stub that checks the page table first.
    pub stubs: u64,
    /// Stubs whose direct access faulted and were rewritten to always call the callbacks.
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
