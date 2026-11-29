use std::cell::Cell;

use jit_rt::{CodeArena, PageTable};

use crate::patch::{FaultError, FaultResult, FaultStatistics, PatchError};
use crate::{Backend, PatchSite, Trampoline, TrampolineInstance};

/// How a faulting fastmem site is handled once its redirect budget is spent.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FaultPolicy {
    pub threshold: u32,
    pub page_table: Option<PageTable>,
}

/// A fastmem site that faulted often enough to be rewritten.
pub struct SiteFault<'a> {
    pub site: &'a PatchSite,
    pub address: *const u8,
    pub trampoline: *const u8,
    pub continuation: *const u8,
    pub page_table: Option<PageTable>,
}

/// The rewrite a backend applied to a faulting site.
pub enum SitePatch {
    /// The site now calls its slow path trampoline.
    Call,
    /// The site now jumps to an out of line stub at the given address.
    Stub(usize),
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

pub(crate) struct FaultState<B: Backend> {
    stubs: B::FaultStubs,
    statistics: Cell<FaultStatistics>,
}

impl<B: Backend> Default for FaultState<B> {
    fn default() -> Self {
        Self {
            stubs: B::FaultStubs::default(),
            statistics: Cell::default(),
        }
    }
}

impl<B: Backend> FaultState<B> {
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

        let fault = SiteFault {
            site,
            address,
            trampoline,
            continuation,
            page_table: policy.page_table,
        };

        match B::patch_fault_site(&self.stubs, fault, arena)? {
            SitePatch::Call => self.count(|statistics| statistics.patched_calls += 1),
            SitePatch::Stub(stub) => {
                patches.stubs[index].set(stub);
                self.count(|statistics| statistics.stubs += 1);
            }
        }

        Ok(FaultResult::Handled)
    }

    pub fn handle_stub(
        &self,
        instruction_address: *const u8,
        arena: &CodeArena,
    ) -> Option<Result<FaultResult, FaultError>> {
        let patched = B::patch_stub(&self.stubs, instruction_address, arena)?;

        if patched.is_ok() {
            self.count(|statistics| statistics.stub_calls += 1);
        }

        Some(patched.map(|()| FaultResult::Handled))
    }

    pub fn forget(&self, patches: &Patches) {
        for stub in &patches.stubs {
            B::forget_stub(&self.stubs, stub.get());
        }
    }

    pub fn clear(&self) {
        B::clear_stubs(&self.stubs);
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
