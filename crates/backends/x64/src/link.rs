use std::cell::Cell;
use std::collections::HashMap;
use std::mem::offset_of;
use std::ptr::{self, NonNull};

use iced_x86::code_asm::*;
use jit_mir::PhysicalRegister;
use jit_rt::CodeArena;

use crate::emit::{ALLOCATABLE_REGISTERS, GPR32, GPR64, XMM};
use crate::{AssemblyError, CallingConvention, PatchSite, PinnedField};

const STUB_SCRATCH_REGISTER: u8 = 12;

const CALLEE_SAVED_XMM: usize = 6;

const LINK_REGISTERS: [PhysicalRegister; 26] = [
    PhysicalRegister::float(0),
    PhysicalRegister::float(1),
    PhysicalRegister::float(2),
    PhysicalRegister::float(3),
    PhysicalRegister::float(4),
    PhysicalRegister::float(5),
    PhysicalRegister::float(6),
    PhysicalRegister::float(7),
    PhysicalRegister::float(8),
    PhysicalRegister::float(9),
    PhysicalRegister::float(10),
    PhysicalRegister::float(11),
    PhysicalRegister::float(12),
    PhysicalRegister::float(13),
    PhysicalRegister::float(14),
    PhysicalRegister::float(15),
    PhysicalRegister::integer(0),
    PhysicalRegister::integer(1),
    PhysicalRegister::integer(2),
    PhysicalRegister::integer(8),
    PhysicalRegister::integer(9),
    PhysicalRegister::integer(10),
    PhysicalRegister::integer(6),
    PhysicalRegister::integer(7),
    PhysicalRegister::integer(5),
    PhysicalRegister::integer(3),
];

pub(crate) const PINNED_REGISTERS: [PhysicalRegister; 2] =
    [PhysicalRegister::integer(3), PhysicalRegister::integer(5)];

const SUCCESSOR_PLACEHOLDER: u64 = 0x6969_6767_6969_6767;

pub(crate) const FRAME_SIZE: i32 = 4088;
pub(crate) const KEY_MIX_SHIFT: u32 = 32;

pub(crate) const EXIT: u64 = 0;
pub(crate) const CONTINUE: u64 = 1;

pub(crate) type LinkTable = HashMap<u64, Link>;
pub(crate) type LinkedEntry = *const u8;
pub(crate) type RunEntry = unsafe extern "C" fn(*mut u8, *mut u8, *mut RunContext, LinkedEntry);

#[derive(Debug)]
struct Stubs {
    exit: Vec<u8>,
    successor: Vec<u8>,
    successor_target: usize,
}

#[derive(Debug)]
pub(crate) struct Registers {
    pub context: u8,
    pub memory: u8,
    pub run: u8,
    pub fields: Vec<PinnedField>,
    pub allocatable: Vec<PhysicalRegister>,
    pub stub_scratch: Option<u8>,
    stubs: Option<Stubs>,
}

impl Registers {
    pub fn standalone(fields: Vec<PinnedField>) -> Self {
        let allocatable = unpinned(&ALLOCATABLE_REGISTERS, &fields);

        Self {
            context: 15,
            memory: 14,
            run: 13,
            fields,
            allocatable,
            stub_scratch: None,
            stubs: None,
        }
    }

    pub fn linked(fields: Vec<PinnedField>) -> Result<Self, AssemblyError> {
        let allocatable = unpinned(&LINK_REGISTERS, &fields);
        debug_assert!(!allocatable.contains(&PhysicalRegister::integer(STUB_SCRATCH_REGISTER)));

        let mut registers = Self {
            context: 15,
            memory: 14,
            run: 13,
            fields,
            allocatable,
            stub_scratch: Some(STUB_SCRATCH_REGISTER),
            stubs: None,
        };

        registers.stubs = Some(Stubs::new(&registers)?);

        Ok(registers)
    }

    pub fn exit_stub(&self, bytes: &mut Vec<u8>, next: Option<u64>) -> Result<(), AssemblyError> {
        let Some(stubs) = &self.stubs else {
            return Err(AssemblyError(
                "exit stubs are only available for linked code".into(),
            ));
        };

        match next {
            Some(next) => {
                let target = bytes.len() + stubs.successor_target;

                bytes.extend_from_slice(&stubs.successor);
                bytes[target..target + 8].copy_from_slice(&next.to_le_bytes());
            }
            None => bytes.extend_from_slice(&stubs.exit),
        }

        Ok(())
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

impl Stubs {
    fn new(registers: &Registers) -> Result<Self, AssemblyError> {
        let run = GPR64[usize::from(registers.run)];
        let status = offset_of!(RunContext, status) as i32;
        let exit = offset_of!(RunContext, exit) as i32;
        let next = offset_of!(RunContext, next) as i32;

        let mut code = CodeAssembler::new(64)?;

        code.mov(qword_ptr(run + status), EXIT as i32)?;
        code.jmp(qword_ptr(run + exit))?;

        let exit_stub = code.assemble(0)?;

        code.reset();
        code.mov(r11, SUCCESSOR_PLACEHOLDER)?;
        code.mov(qword_ptr(run + next), r11)?;
        code.mov(qword_ptr(run + status), CONTINUE as i32)?;
        code.jmp(qword_ptr(run + exit))?;

        let successor = code.assemble(0)?;
        let placeholder = SUCCESSOR_PLACEHOLDER.to_le_bytes();
        let successor_target = successor
            .windows(8)
            .position(|window| window == placeholder)
            .ok_or_else(|| AssemblyError("successor stub lost its target".into()))?;

        Ok(Self {
            exit: exit_stub,
            successor,
            successor_target,
        })
    }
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
    pub linking: bool,
    pub links: &'a mut LinkTable,
    pub cells: &'a mut SiteCells,
    pub ring: *const ReturnRing,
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
        let relative = target as i128 - (self.displacement as i128 + 4);
        let relative = i32::try_from(relative)
            .map_err(|_| std::io::Error::other("linked target is outside rel32 range"))?;

        unsafe { arena.patch(self.displacement, &relative.to_le_bytes()) }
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
}

pub(crate) fn trampoline(
    convention: CallingConvention,
    registers: &Registers,
) -> Result<(Vec<u8>, usize), AssemblyError> {
    let context = GPR64[usize::from(registers.context)];
    let memory = GPR64[usize::from(registers.memory)];
    let run = GPR64[usize::from(registers.run)];

    let (saved, saved_xmm, arguments): (&[AsmRegister64], &[AsmRegisterXmm], [AsmRegister64; 4]) =
        match convention {
            CallingConvention::Windows => (
                &[rbx, rbp, rsi, rdi, r12, r13, r14, r15],
                &XMM[CALLEE_SAVED_XMM..],
                [rcx, rdx, r8, r9],
            ),
            CallingConvention::SystemV => {
                (&[rbx, rbp, r12, r13, r14, r15], &[], [rdi, rsi, rdx, rcx])
            }
        };
    let xmm_bytes = (saved_xmm.len() * 16) as i32;

    let mut code = CodeAssembler::new(64)?;

    for &register in saved {
        code.push(register)?;
    }

    if xmm_bytes != 0 {
        code.sub(rsp, xmm_bytes)?;

        for (index, &register) in saved_xmm.iter().enumerate() {
            code.movdqu(xmmword_ptr(rsp + index as i32 * 16), register)?;
        }
    }

    code.sub(rsp, FRAME_SIZE)?;
    code.test(byte_ptr(rsp), 0)?;
    code.mov(r11, arguments[3])?;
    code.mov(context, arguments[0])?;
    code.mov(memory, arguments[1])?;
    code.mov(run, arguments[2])?;

    for field in &registers.fields {
        load_field(&mut code, registers.context, field)?;
    }

    code.jmp(r11)?;

    let mut bytes = code.assemble(0)?;
    let exit = bytes.len();

    code.reset();

    for field in &registers.fields {
        store_field(&mut code, registers.context, field)?;
    }

    code.add(rsp, FRAME_SIZE)?;

    if xmm_bytes != 0 {
        for (index, &register) in saved_xmm.iter().enumerate() {
            code.movdqu(register, xmmword_ptr(rsp + index as i32 * 16))?;
        }

        code.add(rsp, xmm_bytes)?;
    }

    for &register in saved.iter().rev() {
        code.pop(register)?;
    }

    code.ret()?;
    bytes.extend(code.assemble(0)?);

    Ok((bytes, exit))
}

pub(crate) fn load_field(
    code: &mut CodeAssembler,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    let context = GPR64[usize::from(context)];
    let register = usize::from(field.register.number());

    match field.slot.bits {
        32 => code.mov(GPR32[register], dword_ptr(context + field.slot.offset))?,
        64 => code.mov(GPR64[register], qword_ptr(context + field.slot.offset))?,
        _ => return Err(AssemblyError("unsupported pinned field width".into())),
    }

    Ok(())
}

pub(crate) fn store_field(
    code: &mut CodeAssembler,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    let context = GPR64[usize::from(context)];
    let register = usize::from(field.register.number());

    match field.slot.bits {
        32 => code.mov(dword_ptr(context + field.slot.offset), GPR32[register])?,
        64 => code.mov(qword_ptr(context + field.slot.offset), GPR64[register])?,
        _ => return Err(AssemblyError("unsupported pinned field width".into())),
    }

    Ok(())
}
