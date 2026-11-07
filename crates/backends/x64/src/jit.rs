use std::collections::HashMap;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::{AtomicPtr, Ordering};

use jit_gir::{
    BlockBuilder, Frontend, Function, Guest, GuestMem, Opcode, Optimizations, SlotLayout, SlotSet,
    Type,
};
use jit_mir::{Allocation, AllocationError, LocalAllocator, MachineFunction};
use jit_rt::{CodeArena, DataMemory, Fastmem, MemoryAccess};

use crate::emit::{assemble_linked, assemble_standalone};
use crate::patch::{FaultError, PatchError};
use crate::link::{
    self, LinkTable, LinkedEntry, Patch, Registers, RunContext, RunEntry, RunResult,
};
use crate::{
    AssemblyError, CallingConvention, ContextSlot, EntryPoint, FaultResult, Instruction,
    LowerError, Lowerer, PatchSite, PinnedField, Trampoline, TrampolineInstance, collect_trampolines,
};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub access: MemoryAccess,
    pub arena_capacity: usize,
    pub max_block_instructions: usize,
    pub optimizations: Optimizations,
    pub pinned: SlotSet,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            access: MemoryAccess::Direct,
            arena_capacity: 16 << 20,
            max_block_instructions: 64,
            optimizations: Optimizations::default(),
            pinned: SlotSet::empty(),
        }
    }
}

#[derive(Debug)]
pub enum JitError {
    Arena(io::Error),
    Patch(io::Error),
    CacheUnavailable,
    Layout(&'static str),
    AddressSpace,
    ProgramCounter,
    Pin(&'static str),
    Memory(u64),
    Translate(u64),
    Lower(LowerError),
    Allocate(AllocationError),
    Assemble(AssemblyError),
}

impl fmt::Display for JitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arena(error) => write!(f, "code arena error: {error}"),
            Self::Patch(error) => write!(
                f,
                "code patch failed with {error}, clear the JIT cache before executing again"
            ),
            Self::CacheUnavailable => {
                f.write_str("JIT cache must be cleared after a failed code patch")
            }
            Self::Layout(slot) => write!(f, "guest slot {slot} lies outside the state type"),
            Self::AddressSpace => f.write_str("guest address space is too large for direct access"),
            Self::ProgramCounter => {
                f.write_str("program counter must name a non-overlapping I32 or I64 guest slot")
            }
            Self::Pin(reason) => write!(f, "cannot pin guest slot to a register: {reason}"),
            Self::Memory(address) => write!(
                f,
                "guest memory is too small for the compiled blocks at 0x{address:x}"
            ),
            Self::Translate(address) => write!(f, "cannot translate guest code at 0x{address:x}"),
            Self::Lower(error) => error.fmt(f),
            Self::Allocate(error) => error.fmt(f),
            Self::Assemble(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for JitError {}

impl From<io::Error> for JitError {
    fn from(error: io::Error) -> Self {
        Self::Arena(error)
    }
}

impl From<LowerError> for JitError {
    fn from(error: LowerError) -> Self {
        Self::Lower(error)
    }
}

impl From<AllocationError> for JitError {
    fn from(error: AllocationError) -> Self {
        Self::Allocate(error)
    }
}

impl From<AssemblyError> for JitError {
    fn from(error: AssemblyError) -> Self {
        Self::Assemble(error)
    }
}

#[derive(Clone, Copy, Debug)]
enum Requirement {
    None,
    Callbacks,
    Direct(usize),
}

impl Requirement {
    fn length(self) -> usize {
        match self {
            Self::None => 0,
            Self::Callbacks => 1,
            Self::Direct(length) => length,
        }
    }
}

struct LinkedBlock {
    entry: LinkedEntry,
    length: usize,
    required_memory: usize,
    patch_sites: Vec<PatchSite>,
    trampolines: Vec<TrampolineInstance>,
}

impl LinkedBlock {
    fn contains(&self, address: *const u8) -> bool {
        let start = self.entry as usize;
        let address = address as usize;

        address >= start && address - start < self.length
    }

    fn patch(
        &self,
        site: &PatchSite,
        arena: &CodeArena,
    ) -> Result<(), PatchError> {
        let trampoline = self
            .trampolines
            .iter()
            .find(|instance| instance.trampoline == Trampoline::from(site))
            .ok_or(PatchError::MissingTrampoline)?;
        let mut bytes = [0x90; 15];
        let length = site.continuation_offset.saturating_sub(site.offset);

        let address = unsafe { self.entry.add(site.offset) };
        let relative = trampoline.address as i128 - (address as i128 + 5);
        let relative = i32::try_from(relative)
            .map_err(|_| PatchError::TrampolineOutOfRange)?;

        // hacky as fuck but sue me
        bytes[0] = 0xe8;
        bytes[1..5].copy_from_slice(&relative.to_le_bytes());

        unsafe { arena.patch(address, &bytes[..length]) }.map_err(|_| PatchError::WriteFailed)
    }
}

fn create_trampoline(
    arena: &CodeArena,
    registers: &Registers,
) -> Result<(RunEntry, *const u8), JitError> {
    let (code, exit) = link::trampoline(CallingConvention::native(), registers)?;
    let entry = arena.allocate(&code)?;

    Ok(unsafe {
        (
            std::mem::transmute::<*const u8, RunEntry>(entry),
            entry.add(exit),
        )
    })
}

#[derive(Default)]
struct Pipeline {
    optimizations: Optimizations,
    lowerer: Lowerer,
    allocator: LocalAllocator,
    allocation: Allocation,
    access_size: u32,
}

impl Pipeline {
    fn run(
        &mut self,
        guest: &Guest,
        registers: &Registers,
        function: &Function,
    ) -> Result<(), JitError> {
        #[cfg(feature = "verify-ir")]
        jit_gir::verify(function, guest).expect("invalid GIR");

        let mut access_size = 0;

        for instruction in &function.instructions {
            if matches!(instruction.opcode, Opcode::Load | Opcode::Store) {
                access_size = access_size.max(instruction.imm);
            }
        }

        self.access_size = access_size;

        let machine = self.lowerer.lower(function, guest)?;
        crate::passes::optimize(machine, self.optimizations);

        self.allocator
            .allocate(machine, &registers.allocatable, &mut self.allocation)?;

        Ok(())
    }

    fn machine(&self) -> &MachineFunction<Instruction> {
        self.lowerer.function()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Listing {
    pub gir: String,
    pub mir: String,
    pub code: Vec<u8>,
}

pub struct Block<S> {
    entry: EntryPoint,
    length: usize,
    memory: Requirement,
    patch_sites: Vec<PatchSite>,
    trampolines: Vec<TrampolineInstance>,
    _arena: Rc<CodeArena>,
    _state: PhantomData<fn(&mut S)>,
}

impl<S> Block<S> {
    pub fn code(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.entry as *const u8, self.length) }
    }

    #[inline]
    pub fn run(&self, state: &mut S, memory: DataMemory<'_>) {
        let memory = match (self.memory, memory) {
            (Requirement::None, _) => ptr::null_mut(),
            (Requirement::Callbacks, DataMemory::Callbacks(callbacks)) => {
                ptr::from_ref(callbacks).cast_mut().cast()
            }
            (Requirement::Direct(length), DataMemory::Direct(memory)) => {
                assert!(
                    memory.size >= length,
                    "direct guest memory must be at least {length} bytes"
                );

                memory.base
            }
            (Requirement::Direct(_), DataMemory::Fastmem(memory)) => memory.direct.base,
            (requirement, _) => panic!("block expects {requirement:?} guest memory"),
        };

        unsafe { (self.entry)(ptr::from_mut(state).cast(), memory) }
    }
}

pub struct Compiler<'g, S> {
    guest: &'g Guest,
    config: Config,
    pipeline: Pipeline,
    registers: Registers,
    arena: Rc<CodeArena>,
    pc: Option<ContextSlot>,
    _state: PhantomData<fn(&mut S)>,
}

impl<'g, S> Compiler<'g, S> {
    pub fn new(guest: &'g Guest, config: Config) -> Result<Self, JitError> {
        let slots = &guest.layout.slots;

        for slot in slots {
            let end = slot.offset as usize + slot.ty.bits().div_ceil(8) as usize;

            if end > size_of::<S>() {
                return Err(JitError::Layout(slot.name));
            }
        }

        let pc = match guest.program_counter {
            Some(id) => {
                let slot = slots.get(id.index()).ok_or(JitError::ProgramCounter)?;

                if overlaps(slots, id.index()) || !matches!(slot.ty, Type::I32 | Type::I64) {
                    return Err(JitError::ProgramCounter);
                }

                Some(ContextSlot {
                    bits: slot.ty.bits(),
                    offset: i32::try_from(slot.offset).map_err(|_| JitError::ProgramCounter)?,
                })
            }
            None => None,
        };

        if matches!(
            config.access,
            MemoryAccess::Direct | MemoryAccess::Fastmem
        )
            && let Some(memory) = guest.memory
        {
            let mask =
                usize::try_from(memory.address_mask()).map_err(|_| JitError::AddressSpace)?;
            mask.checked_add(8).ok_or(JitError::AddressSpace)?;
        }

        let mut fields = Vec::new();

        for id in config.pinned.iter() {
            let slot = slots
                .get(id.index())
                .ok_or(JitError::Pin("pinned slot is out of range"))?;
            let register = *link::PINNED_REGISTERS
                .get(fields.len())
                .ok_or(JitError::Pin("too many pinned slots"))?;

            if !matches!(slot.ty, Type::I32 | Type::I64) {
                return Err(JitError::Pin("pinned slot must be I32 or I64"));
            }

            if overlaps(slots, id.index()) {
                return Err(JitError::Pin("pinned slot overlaps another slot"));
            }

            if guest.program_counter == Some(id) {
                return Err(JitError::Pin("program counter cannot be pinned"));
            }

            let offset = i32::try_from(slot.offset)
                .map_err(|_| JitError::Pin("pinned slot offset exceeds signed displacement"))?;
            let slot = ContextSlot {
                offset,
                bits: slot.ty.bits(),
            };

            fields.push(PinnedField { slot, register });
        }

        Ok(Self {
            guest,
            config,
            pipeline: Pipeline {
                optimizations: config.optimizations,
                lowerer: Lowerer::new(
                    CallingConvention::native(),
                    config.access,
                    config.optimizations,
                    fields.clone(),
                ),
                ..Pipeline::default()
            },
            registers: Registers::standalone(fields),
            arena: Rc::new(CodeArena::new(config.arena_capacity)?),
            pc,
            _state: PhantomData,
        })
    }

    pub fn compile(
        &mut self,
        function: &Function,
        memory: &DataMemory<'_>,
    ) -> Result<Block<S>, JitError> {
        self.pipeline.run(self.guest, &self.registers, function)?;

        let code = assemble_standalone(
            self.pipeline.machine(),
            &self.pipeline.allocation,
            CallingConvention::native(),
            &self.registers,
        )?;
        let length = code.bytes.len();
        let (entry, trampolines) = self.allocate_block(code.bytes, &code.patch_sites, memory)?;

        Ok(Block {
            entry: unsafe { std::mem::transmute::<*const u8, EntryPoint>(entry) },
            length,
            memory: self.memory_requirement(),
            patch_sites: code.patch_sites,
            trampolines,
            _arena: Rc::clone(&self.arena),
            _state: PhantomData,
        })
    }

    pub fn machine(&self) -> &MachineFunction<Instruction> {
        self.pipeline.machine()
    }

    fn memory_requirement(&self) -> Requirement {
        match (
            self.pipeline.access_size,
            self.config.access,
            self.guest.memory,
        ) {
            (0, _, _) | (_, _, None) => Requirement::None,
            (_, MemoryAccess::Callbacks, _) => Requirement::Callbacks,
            (size, MemoryAccess::Direct | MemoryAccess::Fastmem, Some(memory)) => {
                Requirement::Direct(memory.address_mask() as usize + size as usize)
            }
        }
    }

    fn allocate_block(
        &self,
        mut bytes: Vec<u8>,
        sites: &[PatchSite],
        memory: &DataMemory<'_>,
    ) -> Result<(*const u8, Vec<TrampolineInstance>), JitError> {
        let mut offsets = Vec::new();

        if let (MemoryAccess::Fastmem, DataMemory::Fastmem(fastmem), Some(memory)) =
            (self.config.access, memory, self.guest.memory)
        {
            for trampoline in collect_trampolines(sites) {
                let offset = bytes.len();
                bytes.extend(trampoline.generate(memory.endian, &fastmem.callbacks)?);
                offsets.push((trampoline, offset));
            }
        }

        let entry = self.arena.allocate(&bytes)?;
        let trampolines = offsets
            .into_iter()
            .map(|(trampoline, offset)| TrampolineInstance {
                trampoline,
                address: unsafe { entry.add(offset) },
            })
            .collect();

        Ok((entry, trampolines))
    }

    fn compile_linked(
        &mut self,
        function: &Function,
        address: u64,
        registers: &Registers,
        links: &mut LinkTable,
        memory: &DataMemory<'_>,
    ) -> Result<LinkedBlock, JitError> {
        self.pipeline.run(self.guest, registers, function)?;

        let code = assemble_linked(
            self.pipeline.machine(),
            &self.pipeline.allocation,
            CallingConvention::native(),
            address,
            registers,
        )?;
        let length = code.bytes.len();
        let (entry, trampolines) = self.allocate_block(code.bytes, &code.patch_sites, memory)?;

        for edge in code.edges {
            let patch = Patch {
                displacement: unsafe { entry.add(edge.displacement) },
                unresolved: unsafe { entry.add(edge.unresolved) },
            };
            let target = links.entry(edge.target).or_default();

            if !target.entry.is_null() {
                patch
                    .apply(&self.arena, target.entry)
                    .map_err(JitError::Patch)?;
            }

            target.incoming.push(patch);
        }

        let target = links.entry(address).or_default();

        for &patch in &target.incoming {
            patch.apply(&self.arena, entry).map_err(JitError::Patch)?;
        }

        target.entry = entry;

        Ok(LinkedBlock {
            entry,
            length,
            required_memory: self.memory_requirement().length(),
            patch_sites: code.patch_sites,
            trampolines,
        })
    }
}

fn overlaps(slots: &[SlotLayout], index: usize) -> bool {
    let slot = &slots[index];
    let start = slot.offset;
    let end = start + slot.ty.bits().div_ceil(8);

    slots.iter().enumerate().any(|(other_index, other)| {
        let other_end = other.offset + other.ty.bits().div_ceil(8);

        other_index != index && start < other_end && other.offset < end
    })
}

const DISPATCH_SLOTS: usize = 4096;

pub struct Jit<'a, F: Frontend> {
    builder: BlockBuilder<'a, F>,
    compiler: Compiler<'a, F::State>,
    registers: Registers,
    lookup: HashMap<u64, LinkedBlock>,
    dispatch: Box<[Option<(u64, LinkedEntry)>; DISPATCH_SLOTS]>,
    links: LinkTable,
    enter: RunEntry,
    exit: *const u8,
    required_memory: usize,
    memory: DataMemory<'a>,
    poisoned: bool,
}

impl<'a, F: Frontend> Jit<'a, F> {
    pub fn new(
        frontend: &'a F,
        config: Config,
        memory: DataMemory<'a>,
    ) -> Result<Self, JitError> {
        let compiler = Compiler::new(frontend.guest(), config)?;
        let registers = Registers::linked(compiler.registers.fields.clone())?;
        let (enter, exit) = create_trampoline(&compiler.arena, &registers)?;

        let mut optimizations = config.optimizations;

        if matches!(
            config.access,
            MemoryAccess::Callbacks | MemoryAccess::Fastmem
        ) {
            optimizations.forward_stores = false;
        }

        Ok(Self {
            builder: BlockBuilder::new(frontend, config.max_block_instructions, optimizations),
            compiler,
            registers,
            lookup: HashMap::new(),
            dispatch: Box::new([None; DISPATCH_SLOTS]),
            links: HashMap::new(),
            enter,
            exit,
            required_memory: 0,
            memory,
            poisoned: false,
        })
    }

    pub fn handle_fault(
        &self,
        instruction_address: *const u8,
        fault_address: *const u8,
    ) -> Result<FaultResult, FaultError> {
        if !self.compiler.arena.contains(instruction_address) {
            return Ok(FaultResult::NotOurs);
        }

        if !matches!(self.compiler.config.access, MemoryAccess::Fastmem) {
            return Err(FaultError::NotFastmem);
        }

        let DataMemory::Fastmem(memory) = &self.memory else {
            return Err(FaultError::NotFastmem);
        };
        if !memory.direct.contains(fault_address) {
            return Err(FaultError::AddressOutsideFastmem);
        }

        let address = instruction_address as usize;
        // TODO: do something less stupid here
        let Some(block) = self.lookup.values().find(|block| block.contains(instruction_address)) else {
            return Err(FaultError::MissingBlock);
        };

        let offset = address - block.entry as usize;
        let Some(site) = block.patch_sites.iter().find(|site| site.offset == offset) else {
            return Err(FaultError::MissingPatchSite);
        };

        block.patch(site, &self.compiler.arena).map_err(FaultError::Patch)?;
        Ok(FaultResult::Handled)
    }

    pub fn run_linked(
        &mut self,
        code: &dyn GuestMem,
        address: u64,
        state: &mut F::State,
        max_blocks: u64,
        signal_pointer: &AtomicPtr<()>,
    ) -> Result<RunResult, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        let (memory, memory_limit) = match (self.compiler.config.access, &self.memory) {
            (
                MemoryAccess::Direct | MemoryAccess::Fastmem,
                DataMemory::Direct(memory) | DataMemory::Fastmem(Fastmem { direct: memory, .. }),
            ) => (memory.base, memory.size),
            (MemoryAccess::Callbacks, DataMemory::Callbacks(callbacks)) => {
                (ptr::from_ref(*callbacks).cast_mut().cast(), 1)
            }
            _ => (ptr::null_mut(), 0),
        };

        let mut remaining = max_blocks;
        let mut next = address;

        while remaining != 0 {
            let address = next;
            let slot = address as usize % DISPATCH_SLOTS;

            let entry = match self.dispatch[slot] {
                Some((tag, entry)) if tag == address => entry,
                _ => self.miss(code, address, slot)?,
            };

            if self.required_memory > memory_limit {
                return Err(JitError::Memory(address));
            }

            let mut context = RunContext {
                remaining,
                next: address,
                status: link::CONTINUE,
                exit: self.exit,
            };

            let enter = self.enter;
            signal_pointer.store(ptr::from_mut(self).cast(), Ordering::Release);

            unsafe {
                enter(
                    ptr::from_mut(state).cast(),
                    memory,
                    &mut context,
                    entry,
                )
            };
            signal_pointer.store(ptr::null_mut(), Ordering::Release);

            remaining = context.remaining;
            next = context.next;

            if context.status == link::EXIT {
                return Ok(RunResult {
                    next: None,
                    blocks: max_blocks - remaining,
                });
            }

            if let Some(pc) = self.compiler.pc {
                unsafe {
                    let target = ptr::from_mut(state).cast::<u8>().add(pc.offset as usize);

                    if pc.bits == 32 {
                        target.cast::<u32>().write_unaligned(next as u32);
                    } else {
                        target.cast::<u64>().write_unaligned(next);
                    }
                }
            }
        }

        Ok(RunResult {
            next: Some(next),
            blocks: max_blocks - remaining,
        })
    }

    #[cold]
    #[inline(never)]
    fn miss(
        &mut self,
        code: &dyn GuestMem,
        address: u64,
        slot: usize,
    ) -> Result<LinkedEntry, JitError> {
        let entry = match self.lookup.get(&address) {
            Some(block) => block.entry,
            None => {
                let block = self
                    .builder
                    .build(code, address)
                    .ok_or(JitError::Translate(address))?;

                let compiled = self
                    .compiler
                    .compile_linked(
                        block.function,
                        address,
                        &self.registers,
                        &mut self.links,
                        &self.memory,
                    )
                    .inspect_err(|error| {
                        if matches!(error, JitError::Patch(_)) {
                            self.poisoned = true;
                        }
                    })?;

                self.required_memory = self.required_memory.max(compiled.required_memory);

                let entry = compiled.entry;
                self.lookup.insert(address, compiled);
                entry
            }
        };

        self.dispatch[slot] = Some((address, entry));

        Ok(entry)
    }

    pub fn block_count(&self) -> usize {
        self.lookup.len()
    }

    pub fn precompile(&mut self, code: &dyn GuestMem, address: u64) -> Result<(), JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        self.miss(code, address, address as usize % DISPATCH_SLOTS)?;

        Ok(())
    }

    pub fn code(&self, address: u64) -> Option<&[u8]> {
        let block = self.lookup.get(&address)?;

        Some(unsafe { std::slice::from_raw_parts(block.entry, block.length) })
    }

    pub fn addresses(&self) -> impl Iterator<Item = u64> + '_ {
        self.lookup.keys().copied()
    }

    pub fn listing(&mut self, code: &dyn GuestMem, address: u64) -> Result<Listing, JitError> {
        self.precompile(code, address)?;

        let guest = self.compiler.guest;
        let block = self
            .builder
            .build(code, address)
            .ok_or(JitError::Translate(address))?;
        let gir = block.function.display(&guest.host_functions).to_string();

        let machine = self
            .compiler
            .pipeline
            .lowerer
            .lower(block.function, guest)?;
        crate::passes::optimize(machine, self.compiler.config.optimizations);
        let mir = machine.to_string();

        let code = self.code(address).unwrap_or_default().to_vec();

        Ok(Listing { gir, mir, code })
    }

    pub fn invalidate(&mut self, address: u64) -> Result<(), JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        if let Some(link) = self.links.get_mut(&address) {
            for &patch in &link.incoming {
                patch
                    .apply(&self.compiler.arena, patch.unresolved)
                    .map_err(|error| {
                        self.poisoned = true;
                        JitError::Patch(error)
                    })?;
            }

            link.entry = ptr::null();
        }

        self.lookup.remove(&address);

        let slot = address as usize % DISPATCH_SLOTS;

        if self.dispatch[slot].is_some_and(|(tag, _)| tag == address) {
            self.dispatch[slot] = None;
        }

        Ok(())
    }

    pub fn clear(&mut self) -> Result<(), JitError> {
        let arena = Rc::new(CodeArena::new(self.compiler.config.arena_capacity)?);
        let (enter, exit) = create_trampoline(&arena, &self.registers)?;

        self.lookup.clear();
        self.dispatch.fill(None);
        self.links.clear();
        self.compiler.arena = arena;
        self.enter = enter;
        self.exit = exit;
        self.required_memory = 0;
        self.poisoned = false;

        Ok(())
    }
}
