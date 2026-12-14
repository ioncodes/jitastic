use std::cell::Cell;
use std::collections::HashMap;
use std::ptr::{self, NonNull};

use jit_mir::PhysicalRegister;
use jit_rt::CodeArena;

use crate::{AssemblyError, Backend, PatchSite, PinnedField};

pub const KEY_MIX_SHIFT: u32 = 32;

pub const EXIT: u64 = 0;
pub const CONTINUE: u64 = 1;

pub const DISPATCH_SLOTS: usize = 4096;
pub const RETURN_SLOTS: usize = 64;
const SITE_CHUNK: usize = 256;

pub type LinkTable = HashMap<u64, Link>;
pub type LinkedEntry = *const u8;
pub type RunEntry = unsafe extern "C" fn(*mut u8, *mut u8, *mut RunContext, LinkedEntry);
pub type EntryPoint = unsafe extern "C" fn(*mut u8, *mut u8);

/// The register assignment for one kind of generated code.
pub struct Registers<B: Backend> {
    pub fields: Vec<PinnedField>,
    pub allocatable: Vec<PhysicalRegister>,
    pub patch_memory: bool,
    stubs: Option<B::LinkStubs>,
}

impl<B: Backend> Registers<B> {
    pub fn standalone(fields: Vec<PinnedField>, patch_memory: bool) -> Self {
        Self {
            patch_memory,
            allocatable: unpinned(B::STANDALONE_REGISTERS, &fields),
            fields,
            stubs: None,
        }
    }

    pub fn linked(fields: Vec<PinnedField>, patch_memory: bool) -> Result<Self, AssemblyError> {
        Ok(Self {
            patch_memory,
            allocatable: unpinned(B::LINKED_REGISTERS, &fields),
            stubs: Some(B::link_stubs()?),
            fields,
        })
    }

    /// Returns the exit stubs of linked code, which standalone code lacks.
    pub fn stubs(&self) -> Option<&B::LinkStubs> {
        self.stubs.as_ref()
    }
}

fn unpinned(registers: &[PhysicalRegister], fields: &[PinnedField]) -> Vec<PhysicalRegister> {
    let mut allocatable = Vec::with_capacity(registers.len());

    for &register in registers {
        let pinned = fields.iter().any(|field| field.register == register);

        if !pinned {
            allocatable.push(register);
        }
    }

    allocatable
}

#[repr(C)]
pub struct EntryCell {
    pub entry: Cell<LinkedEntry>,
}

impl EntryCell {
    pub fn allocate() -> NonNull<Self> {
        let cell = Box::new(Self {
            entry: Cell::new(ptr::null()),
        });

        NonNull::from(Box::leak(cell))
    }
}

#[repr(C)]
pub struct DispatchEntry {
    pub tag: Cell<u64>,
    pub link: Cell<*const EntryCell>,
}

impl DispatchEntry {
    pub fn empty(link: *const EntryCell) -> Self {
        Self {
            tag: Cell::new(u64::MAX),
            link: Cell::new(link),
        }
    }

    pub fn reset(&self, empty: *const EntryCell) {
        self.tag.set(u64::MAX);
        self.link.set(empty);
    }
}

pub type DispatchTable = [DispatchEntry; DISPATCH_SLOTS];

#[repr(C)]
pub struct ReturnRing {
    pub top: Cell<u64>,
    pub entries: [DispatchEntry; RETURN_SLOTS],
}

impl ReturnRing {
    pub fn allocate(empty: *const EntryCell) -> NonNull<Self> {
        let ring = Box::new(Self {
            top: Cell::new(0),
            entries: std::array::from_fn(|_| DispatchEntry::empty(empty)),
        });

        NonNull::from(Box::leak(ring))
    }

    pub fn reset(&self, empty: *const EntryCell) {
        self.top.set(0);

        for entry in &self.entries {
            entry.reset(empty);
        }
    }
}

#[derive(Default)]
pub struct SiteCells {
    chunks: Vec<NonNull<[DispatchEntry; SITE_CHUNK]>>,
    used: usize,
}

impl SiteCells {
    pub fn allocate(&mut self, empty: *const EntryCell) -> *const DispatchEntry {
        if self.used == self.chunks.len() * SITE_CHUNK {
            let chunk = Box::new(std::array::from_fn(|_| DispatchEntry::empty(empty)));

            self.chunks.push(NonNull::from(Box::leak(chunk)));
        }

        let chunk = unsafe { self.chunks[self.used / SITE_CHUNK].as_ref() };
        let entry = &chunk[self.used % SITE_CHUNK];
        self.used += 1;
        entry.reset(empty);

        entry
    }

    pub fn clear(&mut self) {
        for chunk in self.chunks.drain(..) {
            drop(unsafe { Box::from_raw(chunk.as_ptr()) });
        }

        self.used = 0;
    }
}

impl Drop for SiteCells {
    fn drop(&mut self) {
        self.clear();
    }
}

pub struct LinkEnvironment<'a> {
    pub linking: bool,
    pub key: u64,
    pub links: &'a mut LinkTable,
    pub cells: &'a mut SiteCells,
    pub ring: *const ReturnRing,
    pub empty: *const EntryCell,
    pub dispatch_shift: u32,
}

pub struct Link {
    pub entry: NonNull<EntryCell>,
    pub incoming: Vec<Patch>,
}

impl Link {
    pub fn cell(&self) -> &EntryCell {
        unsafe { self.entry.as_ref() }
    }
}

impl Default for Link {
    fn default() -> Self {
        Self {
            entry: EntryCell::allocate(),
            incoming: Vec::new(),
        }
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        drop(unsafe { Box::from_raw(self.entry.as_ptr()) });
    }
}

#[derive(Clone, Copy)]
pub struct Patch {
    pub displacement: *const u8,
    pub unresolved: *const u8,
}

impl Patch {
    pub(crate) fn apply<B: Backend>(
        self,
        arena: &CodeArena,
        target: *const u8,
    ) -> std::io::Result<()> {
        unsafe { B::patch_link(arena, self.displacement, target) }
    }
}

pub struct Relocation {
    pub displacement: usize,
    pub target: u64,
    pub unresolved: usize,
}

pub struct LinkedCode {
    pub bytes: Vec<u8>,
    pub edges: Vec<Relocation>,
    pub patch_sites: Vec<PatchSite>,
}

/// The state shared between the entry trampoline and linked blocks.
///
/// Generated code addresses the fields by offset, so new fields go last.
#[repr(C)]
pub struct RunContext {
    pub next: u64,
    pub status: u64,
    pub exit: *const u8,
    pub dispatch: *const DispatchEntry,
    pub ring: *const ReturnRing,
}
