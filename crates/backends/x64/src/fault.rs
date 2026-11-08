use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ops::Range;

use jit_rt::{CodeArena, PageTable};

use crate::patch::{FaultError, FaultResult, FaultStatistics, PatchError};
use crate::stub::{PATCH_BYTES, generate_stub};
use crate::{PatchSite, Trampoline, TrampolineInstance};

const CALL: u8 = 0xe8;
const JUMP: u8 = 0xe9;
const NOP: u8 = 0x90;

#[derive(Clone, Copy, Debug)]
pub(crate) struct FaultPolicy {
    pub threshold: u32,
    pub page_table: Option<PageTable>,
    pub scratch: Option<u8>,
    pub memory: u8,
}

pub(crate) struct Patches {
    sites: Vec<PatchSite>,
    trampolines: Vec<TrampolineInstance>,
    faults: Vec<Cell<u32>>,
    stubs: Vec<Cell<usize>>,
}

impl Patches {
    pub fn new(sites: Vec<PatchSite>, trampolines: Vec<TrampolineInstance>) -> Self {
        let faults = sites.iter().map(|_| Cell::new(0)).collect();
        let stubs = sites.iter().map(|_| Cell::new(0)).collect();

        Self {
            sites,
            trampolines,
            faults,
            stubs,
        }
    }

    fn trampoline(&self, site: &PatchSite) -> Result<*const u8, FaultError> {
        let trampoline = Trampoline::from(site);
        let instance = self
            .trampolines
            .iter()
            .find(|instance| instance.trampoline == trampoline);

        instance
            .map(|instance| instance.address)
            .ok_or(FaultError::Patch(PatchError::MissingTrampoline))
    }
}

struct StubRef {
    inline: Range<usize>,
    trampoline: *const u8,
}

#[derive(Default)]
pub(crate) struct FaultState {
    stubs: RefCell<BTreeMap<usize, StubRef>>,
    statistics: Cell<FaultStatistics>,
}

impl FaultState {
    pub fn handle_site(
        &self,
        patches: &Patches,
        entry: *const u8,
        offset: usize,
        arena: &CodeArena,
        policy: FaultPolicy,
    ) -> Result<FaultResult, FaultError> {
        let index = patches
            .sites
            .iter()
            .position(|site| site.offset == offset)
            .ok_or(FaultError::MissingPatchSite)?;
        let site = &patches.sites[index];
        let trampoline = patches.trampoline(site)?;
        let address = unsafe { entry.add(site.offset) };
        let continuation = unsafe { entry.add(site.continuation_offset) };
        let faults = patches.faults[index].get();

        if faults < policy.threshold {
            patches.faults[index].set(faults + 1);
            self.count(|statistics| statistics.redirected += 1);

            return Ok(FaultResult::Redirect {
                target: trampoline,
                return_address: continuation,
            });
        }

        let length = site.continuation_offset - site.offset;

        match (policy.page_table, policy.scratch) {
            (Some(page_table), Some(scratch)) => {
                let mut inline = 0..0;
                let stub = arena.allocate_with::<FaultError>(|stub| {
                    let code = generate_stub(
                        stub,
                        site,
                        trampoline,
                        continuation,
                        page_table,
                        scratch,
                        policy.memory,
                    )
                    .map_err(|_| FaultError::Patch(PatchError::StubFailed))?;
                    inline = code.inline;

                    Ok(code.bytes)
                })?;

                patch_branch(arena, address, length, JUMP, stub)?;
                patches.stubs[index].set(stub as usize);
                self.stubs
                    .borrow_mut()
                    .insert(stub as usize, StubRef { inline, trampoline });
                self.count(|statistics| statistics.stubs += 1);
            }
            _ => {
                patch_branch(arena, address, length, CALL, trampoline)?;
                self.count(|statistics| statistics.patched_calls += 1);
            }
        }

        Ok(FaultResult::Handled)
    }

    pub fn handle_stub(
        &self,
        instruction_address: *const u8,
        arena: &CodeArena,
    ) -> Option<Result<FaultResult, FaultError>> {
        let address = instruction_address as usize;
        let stubs = self.stubs.borrow();
        let (_, stub) = stubs.range(..=address).next_back()?;

        if !stub.inline.contains(&address) {
            return None;
        }

        let inline = stub.inline.start as *const u8;
        let patched = patch_branch(arena, inline, stub.inline.len(), CALL, stub.trampoline);

        if patched.is_ok() {
            self.count(|statistics| statistics.stub_calls += 1);
        }

        Some(patched.map(|()| FaultResult::Handled))
    }

    pub fn forget(&self, patches: &Patches) {
        let mut stubs = self.stubs.borrow_mut();

        for stub in &patches.stubs {
            stubs.remove(&stub.get());
        }
    }

    pub fn clear(&self) {
        self.stubs.borrow_mut().clear();
    }

    pub fn statistics(&self) -> FaultStatistics {
        self.statistics.get()
    }

    fn count(&self, update: impl FnOnce(&mut FaultStatistics)) {
        let mut statistics = self.statistics.get();
        update(&mut statistics);
        self.statistics.set(statistics);
    }
}

fn patch_branch(
    arena: &CodeArena,
    address: *const u8,
    length: usize,
    opcode: u8,
    target: *const u8,
) -> Result<(), FaultError> {
    let relative = target as i128 - (address as i128 + PATCH_BYTES as i128);
    let relative =
        i32::try_from(relative).map_err(|_| FaultError::Patch(PatchError::TrampolineOutOfRange))?;
    let mut bytes = vec![NOP; length.max(PATCH_BYTES)];
    bytes[0] = opcode;
    bytes[1..PATCH_BYTES].copy_from_slice(&relative.to_le_bytes());

    unsafe { arena.patch(address, &bytes) }.map_err(|_| FaultError::Patch(PatchError::WriteFailed))
}
