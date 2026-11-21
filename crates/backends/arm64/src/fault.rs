use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ops::Range;

use jit_rt::{CodeArena, PageTable};

use crate::asm;
use crate::patch::{FaultError, FaultResult, FaultStatistics, PatchError};
use crate::{PatchSite, Trampoline, TrampolineInstance};

#[allow(dead_code)]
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

        patch_branch(arena, address, true, trampoline)?;
        self.count(|statistics| statistics.patched_calls += 1);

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
        let patched = patch_branch(arena, inline, true, stub.trampoline);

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
    link: bool,
    target: *const u8,
) -> Result<(), FaultError> {
    let word = asm::branch_word(link, address as usize, target as usize)
        .ok_or(FaultError::Patch(PatchError::TrampolineOutOfRange))?;

    unsafe { arena.patch(address, &word.to_le_bytes()) }
        .map_err(|_| FaultError::Patch(PatchError::WriteFailed))
}
