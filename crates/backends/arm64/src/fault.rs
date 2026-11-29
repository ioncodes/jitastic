use jit_backend::fault::{SiteFault, SitePatch};
use jit_backend::{FaultError, PatchError};
use jit_rt::CodeArena;

use crate::asm;

/// Replaces a faulting fastmem access with a call to its trampoline.
pub(crate) fn patch_site(fault: SiteFault<'_>, arena: &CodeArena) -> Result<SitePatch, FaultError> {
    let word = asm::branch_word(true, fault.address as usize, fault.trampoline as usize)
        .ok_or(FaultError::Patch(PatchError::TrampolineOutOfRange))?;

    unsafe { arena.patch(fault.address, &word.to_le_bytes()) }
        .map_err(|_| FaultError::Patch(PatchError::WriteFailed))?;

    Ok(SitePatch::Call)
}
