use std::cell::Cell;
use std::collections::HashMap;
use std::mem::offset_of;
use std::ptr::{self, NonNull};

use jit_mir::PhysicalRegister;
use jit_rt::CodeArena;

use crate::asm::{self, Ops, asm};
use crate::emit::{ALLOCATABLE_REGISTERS, SCRATCH, SCRATCH2};
use crate::{AssemblyError, CallingConvention, PatchSite, PinnedField};

pub(crate) const CONTEXT: u8 = 19;
pub(crate) const MEMORY: u8 = 20;
pub(crate) const RUN: u8 = 21;

pub(crate) const PINNED_REGISTERS: [PhysicalRegister; 2] =
    [PhysicalRegister::integer(22), PhysicalRegister::integer(23)];

pub(crate) const FRAME_SIZE: u32 = 4096;
pub(crate) const KEY_MIX_SHIFT: u32 = 32;

pub(crate) const EXIT: u64 = 0;
pub(crate) const CONTINUE: u64 = 1;

pub(crate) type LinkTable = HashMap<u64, Link>;
pub(crate) type LinkedEntry = *const u8;
pub(crate) type RunEntry = unsafe extern "C" fn(*mut u8, *mut u8, *mut RunContext, LinkedEntry);

#[derive(Debug)]
pub(crate) struct Registers {
    pub context: u8,
    pub memory: u8,
    pub run: u8,
    pub fields: Vec<PinnedField>,
    pub allocatable: Vec<PhysicalRegister>,
    pub stub_scratch: Option<u8>,
    linked: bool,
}

impl Registers {
    pub fn standalone(fields: Vec<PinnedField>) -> Self {
        let allocatable = unpinned(&ALLOCATABLE_REGISTERS, &fields);

        Self {
            context: CONTEXT,
            memory: MEMORY,
            run: RUN,
            fields,
            allocatable,
            stub_scratch: None,
            linked: false,
        }
    }

    pub fn linked(fields: Vec<PinnedField>) -> Result<Self, AssemblyError> {
        let allocatable = unpinned(&ALLOCATABLE_REGISTERS, &fields);

        Ok(Self {
            context: CONTEXT,
            memory: MEMORY,
            run: RUN,
            fields,
            allocatable,
            stub_scratch: None,
            linked: true,
        })
    }

    pub fn exit_stub(&self, ops: &mut Ops, next: Option<u64>) -> Result<(), AssemblyError> {
        if !self.linked {
            return Err(AssemblyError(
                "exit stubs are only available for linked code".into(),
            ));
        }

        let run = self.run;
        let status = offset_of!(RunContext, status) as u32;
        let exit = offset_of!(RunContext, exit) as u32;
        let next_offset = offset_of!(RunContext, next) as u32;

        match next {
            Some(next) => {
                let literal = asm::label(ops);
                asm!(ops
                    ; ldr X(SCRATCH), =>literal
                    ; str X(SCRATCH), [X(run), #next_offset]
                    ; movz X(SCRATCH), #CONTINUE as u32
                    ; str X(SCRATCH), [X(run), #status]
                    ; ldr X(SCRATCH), [X(run), #exit]
                    ; br X(SCRATCH)
                    ; =>literal
                    ; .u64 next
                );
            }
            None => {
                asm!(ops
                    ; str xzr, [X(run), #status]
                    ; ldr X(SCRATCH), [X(run), #exit]
                    ; br X(SCRATCH)
                );
            }
        }

        Ok(())
    }

    pub fn continue_with_scratch(&self, ops: &mut Ops) -> Result<(), AssemblyError> {
        if !self.linked {
            return Err(AssemblyError(
                "exit stubs are only available for linked code".into(),
            ));
        }

        let run = self.run;
        let status = offset_of!(RunContext, status) as u32;
        let exit = offset_of!(RunContext, exit) as u32;
        let next_offset = offset_of!(RunContext, next) as u32;

        asm!(ops
            ; str X(SCRATCH), [X(run), #next_offset]
            ; movz X(SCRATCH), #CONTINUE as u32
            ; str X(SCRATCH), [X(run), #status]
            ; ldr X(SCRATCH), [X(run), #exit]
            ; br X(SCRATCH)
        );

        Ok(())
    }
}

const _: () = assert!(EXIT == 0, "the exit stub stores xzr as the exit status");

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

pub(crate) const DISPATCH_SLOTS: usize = 4096;
pub(crate) const RETURN_SLOTS: usize = 64;
const SITE_CHUNK: usize = 256;

#[repr(C)]
pub(crate) struct EntryCell {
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
pub(crate) struct DispatchEntry {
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

pub(crate) type DispatchTable = [DispatchEntry; DISPATCH_SLOTS];

#[repr(C)]
pub(crate) struct ReturnRing {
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
pub(crate) struct SiteCells {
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

pub(crate) struct LinkEnvironment<'a> {
    pub key: u64,
    pub linking: bool,
    pub links: &'a mut LinkTable,
    pub cells: &'a mut SiteCells,
    pub empty: *const EntryCell,
    pub dispatch_shift: u32,
}

pub(crate) struct Link {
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
pub(crate) struct Patch {
    pub displacement: *const u8,
    pub unresolved: *const u8,
}

impl Patch {
    pub fn apply(self, arena: &CodeArena, target: *const u8) -> std::io::Result<()> {
        let word = asm::branch_word(false, self.displacement as usize, target as usize)
            .ok_or_else(|| std::io::Error::other("linked target is outside branch range"))?;

        unsafe { arena.patch(self.displacement, &word.to_le_bytes()) }
    }
}

pub(crate) struct Relocation {
    pub displacement: usize,
    pub target: u64,
    pub unresolved: usize,
}

pub(crate) struct LinkedCode {
    pub bytes: Vec<u8>,
    pub edges: Vec<Relocation>,
    pub patch_sites: Vec<PatchSite>,
}

#[repr(C)]
pub(crate) struct RunContext {
    pub next: u64,
    pub status: u64,
    pub exit: *const u8,
    pub dispatch: *const DispatchEntry,
    pub ring: *const ReturnRing,
}

pub(crate) fn trampoline(
    _convention: CallingConvention,
    registers: &Registers,
) -> Result<(Vec<u8>, usize), AssemblyError> {
    let mut ops = asm::new_ops();
    let (context, memory, run) = (registers.context, registers.memory, registers.run);

    asm!(ops
        ; stp x29, x30, [sp, -16]!
        ; mov x29, sp
        ; stp x19, x20, [sp, -16]!
        ; stp x21, x22, [sp, -16]!
        ; stp x23, x24, [sp, -16]!
        ; stp x25, x26, [sp, -16]!
        ; stp x27, x28, [sp, -16]!
        ; sub sp, sp, #FRAME_SIZE >> 12, lsl 12
        ; mov X(context), x0
        ; mov X(memory), x1
        ; mov X(run), x2
    );

    for field in &registers.fields {
        load_field(&mut ops, context, field)?;
    }

    asm!(ops; br x3);

    let exit = asm::offset(&ops);

    for field in &registers.fields {
        store_field(&mut ops, context, field)?;
    }

    asm!(ops
        ; add sp, sp, #FRAME_SIZE >> 12, lsl 12
        ; ldp x27, x28, [sp], 16
        ; ldp x25, x26, [sp], 16
        ; ldp x23, x24, [sp], 16
        ; ldp x21, x22, [sp], 16
        ; ldp x19, x20, [sp], 16
        ; ldp x29, x30, [sp], 16
        ; ret
    );

    let code = asm::finalize(ops).map_err(AssemblyError)?;

    Ok((code, exit))
}

const _: () = assert!(FRAME_SIZE.is_multiple_of(4096) && FRAME_SIZE >> 12 < 4096);

pub(crate) fn access(
    ops: &mut Ops,
    load: bool,
    size: u32,
    register: u8,
    base: u8,
    offset: i64,
    float: bool,
) {
    let encoded = if float {
        asm::ldst_fp(ops, load, size, register, base, offset)
    } else {
        asm::ldst(ops, load, size, register, base, offset)
    };

    if encoded {
        return;
    }

    let scratch = if !float && load && register != base {
        register
    } else {
        SCRATCH2
    };

    asm::mov_imm(ops, true, scratch, offset as u64);
    asm!(ops; add X(scratch), X(base), X(scratch));

    if float {
        asm::ldst_fp(ops, load, size, register, scratch, 0);
    } else {
        asm::ldst(ops, load, size, register, scratch, 0);
    }
}

fn field_size(field: &PinnedField) -> Result<u32, AssemblyError> {
    match field.slot.bits {
        32 => Ok(4),
        64 => Ok(8),
        _ => Err(AssemblyError("unsupported pinned field width".into())),
    }
}

pub(crate) fn load_field(
    ops: &mut Ops,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    access_field(ops, true, context, field)
}

pub(crate) fn store_field(
    ops: &mut Ops,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    access_field(ops, false, context, field)
}

fn access_field(
    ops: &mut Ops,
    load: bool,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    let size = field_size(field)?;
    let offset = i64::from(field.slot.offset);

    access(
        ops,
        load,
        size,
        field.register.number(),
        context,
        offset,
        false,
    );

    Ok(())
}
