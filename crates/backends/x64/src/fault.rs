use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;

use iced_x86::{Code, Encoder, Instruction};
use jit_backend::fault::{SiteFault, SitePatch};
use jit_backend::{FaultError, PatchError};
use jit_rt::CodeArena;

use crate::link::{MEMORY, STUB_SCRATCH};
use crate::stub::{PATCH_BYTES, generate_stub};

struct StubRef {
    inline: Range<usize>,
    trampoline: *const u8,
}

/// The out of line stubs of rewritten fastmem sites, keyed by address.
#[derive(Default)]
pub struct FaultStubs(RefCell<BTreeMap<usize, StubRef>>);

/// Rewrites a faulting fastmem site.
///
/// With a page table the site jumps to a stub that checks the page and only
/// calls the trampoline for unmapped pages. Without one it calls the
/// trampoline directly.
pub(crate) fn patch_site(
    stubs: &FaultStubs,
    fault: SiteFault<'_>,
    arena: &CodeArena,
) -> Result<SitePatch, FaultError> {
    let site = fault.site;
    let length = site.continuation_offset - site.offset;

    let Some(page_table) = fault.page_table else {
        patch_branch(
            arena,
            fault.address,
            length,
            Code::Call_rel32_64,
            fault.trampoline,
        )?;
        return Ok(SitePatch::Call);
    };

    let mut inline = 0..0;

    // The stub and the jump to it share one batch, which ends before the
    // faulting code resumes.
    let stub = arena
        .batch(|| {
            let stub = arena.allocate_with::<FaultError>(|stub| {
                let code = generate_stub(
                    stub,
                    site,
                    fault.trampoline,
                    fault.continuation,
                    page_table,
                    STUB_SCRATCH,
                    MEMORY,
                )
                .map_err(|_| FaultError::Patch(PatchError::StubFailed))?;
                inline = code.inline;

                Ok(code.bytes)
            })?;

            patch_branch(arena, fault.address, length, Code::Jmp_rel32_64, stub)?;

            Ok::<_, FaultError>(stub)
        })
        .map_err(|_| FaultError::Patch(PatchError::WriteFailed))??;

    stubs.0.borrow_mut().insert(
        stub as usize,
        StubRef {
            inline,
            trampoline: fault.trampoline,
        },
    );

    Ok(SitePatch::Stub(stub as usize))
}

/// Turns the inline check of a stub that faulted into a trampoline call.
pub(crate) fn patch_stub(
    stubs: &FaultStubs,
    instruction_address: *const u8,
    arena: &CodeArena,
) -> Option<Result<(), FaultError>> {
    let address = instruction_address as usize;
    let stubs = stubs.0.borrow();
    let (_, stub) = stubs.range(..=address).next_back()?;

    if !stub.inline.contains(&address) {
        return None;
    }

    let inline = stub.inline.start as *const u8;

    Some(patch_branch(
        arena,
        inline,
        stub.inline.len(),
        Code::Call_rel32_64,
        stub.trampoline,
    ))
}

pub(crate) fn forget_stub(stubs: &FaultStubs, stub: usize) {
    stubs.0.borrow_mut().remove(&stub);
}

pub(crate) fn clear_stubs(stubs: &FaultStubs) {
    stubs.0.borrow_mut().clear();
}

fn patch_branch(
    arena: &CodeArena,
    address: *const u8,
    length: usize,
    code: Code,
    target: *const u8,
) -> Result<(), FaultError> {
    let failed = |_| FaultError::Patch(PatchError::StubFailed);
    let mut encoder = Encoder::try_with_capacity(64, length.max(PATCH_BYTES)).map_err(failed)?;
    let branch = Instruction::with_branch(code, target as u64).map_err(failed)?;
    let start = address as u64;
    let written = encoder
        .encode(&branch, start)
        .map_err(|_| FaultError::Patch(PatchError::TrampolineOutOfRange))?;

    for offset in written..length {
        encoder
            .encode(&Instruction::with(Code::Nopd), start + offset as u64)
            .map_err(failed)?;
    }

    let bytes = encoder.take_buffer();

    unsafe { arena.patch(address, &bytes) }.map_err(|_| FaultError::Patch(PatchError::WriteFailed))
}
