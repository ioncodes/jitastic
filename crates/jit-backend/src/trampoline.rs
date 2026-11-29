use std::collections::HashSet;

use jit_mir::PhysicalRegister;

use crate::{PatchKind, PatchSite};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Trampoline {
    pub kind: PatchKind,
    pub size: u32,
    pub address_register: PhysicalRegister,
}

pub struct TrampolineInstance {
    pub trampoline: Trampoline,
    pub address: *const u8,
}

impl From<&PatchSite> for Trampoline {
    fn from(site: &PatchSite) -> Self {
        Self {
            kind: site.kind,
            size: site.size,
            address_register: site.address_register,
        }
    }
}

pub fn collect_trampolines(sites: &[PatchSite]) -> HashSet<Trampoline> {
    sites.iter().map(Trampoline::from).collect()
}
