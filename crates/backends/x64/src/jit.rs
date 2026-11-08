use crate::active::ActiveRun;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::rc::Rc;

use jit_gir::{
    BlockBuilder, CodeDependency, Effects, Frontend, Function, Guest, GuestMem, Location, Opcode,
    Optimizations, SlotLayout, SlotSet, Type,
};
use jit_mir::{Allocation, AllocationError, LocalAllocator, MachineFunction};
use jit_rt::{CodeArena, DataMemory, Fastmem, MemoryAccess};

use crate::emit::{assemble_linked, assemble_standalone};
use crate::fault::{FaultPolicy, FaultState, Patches};
use crate::link::{
    self, DISPATCH_SLOTS, DispatchEntry, DispatchTable, EntryCell, LinkEnvironment, LinkTable,
    LinkedEntry, Patch, Registers, ReturnRing, RunContext, RunEntry, SiteCells,
};
use crate::patch::{FaultError, FaultStatistics};
use crate::{
    AssemblyError, CallingConvention, ContextSlot, EntryPoint, FaultResult, Instruction,
    LowerError, Lowerer, PatchSite, PinnedField, Trampoline, TrampolineInstance,
    collect_trampolines,
};

#[derive(Debug, Default)]
pub struct Compilation {
    pub compiled: bool,
    pub activated_dependencies: Vec<CodeDependency>,
}

#[derive(Debug)]
pub struct Invalidation<L> {
    pub locations: Vec<L>,
    pub released_dependencies: Vec<CodeDependency>,
}

impl<L> Default for Invalidation<L> {
    fn default() -> Self {
        Self {
            locations: Vec::new(),
            released_dependencies: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub access: MemoryAccess,
    pub memory_effects: Effects,
    pub linking: bool,
    pub arena_capacity: usize,
    pub max_block_instructions: usize,
    pub optimizations: Optimizations,
    pub pinned: SlotSet,
    pub dispatch_shift: u32,
    pub fault_patch_threshold: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            access: MemoryAccess::Direct,
            memory_effects: Effects::ALL,
            linking: true,
            arena_capacity: 16 << 20,
            max_block_instructions: 64,
            optimizations: Optimizations::default(),
            pinned: SlotSet::empty(),
            dispatch_shift: 0,
            fault_patch_threshold: 0,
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
            Self::Pin(reason) => write!(f, "cannot pin guest slot to a register: {reason}"),
            Self::Memory(key) => write!(
                f,
                "guest memory is too small for the compiled blocks at location 0x{key:x}"
            ),
            Self::Translate(key) => write!(f, "cannot translate guest code at location 0x{key:x}"),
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
    patches: Patches,
}

impl LinkedBlock {
    fn contains(&self, address: *const u8) -> bool {
        let start = self.entry as usize;
        let address = address as usize;

        address >= start && address - start < self.length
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
    patches: Patches,
    faults: FaultState,
    policy: FaultPolicy,
    fastmem: Option<Range<usize>>,
    arena: Rc<CodeArena>,
    _state: PhantomData<fn(&mut S)>,
}

impl<S> Block<S> {
    pub fn code(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.entry as *const u8, self.length) }
    }

    pub fn handle_fault(
        &self,
        instruction_address: *const u8,
        fault_address: *const u8,
    ) -> Result<FaultResult, FaultError> {
        let entry = self.entry as *const u8;
        let offset = (instruction_address as usize).wrapping_sub(entry as usize);

        if offset >= self.length {
            return Ok(FaultResult::NotOurs);
        }

        let Some(memory) = &self.fastmem else {
            return Err(FaultError::NotFastmem);
        };

        if !memory.contains(&(fault_address as usize)) {
            return Err(FaultError::AddressOutsideFastmem);
        }

        self.faults
            .handle_site(&self.patches, entry, offset, &self.arena, self.policy)
    }

    #[inline]
    pub fn run(&self, state: &mut S, memory: DataMemory<'_>) {
        let memory_pointer = match (self.memory, &memory) {
            (Requirement::None, _) => ptr::null_mut(),
            (Requirement::Callbacks, DataMemory::Callbacks(callbacks)) => {
                ptr::from_ref(callbacks).cast_mut().cast()
            }
            (
                Requirement::Direct(length),
                DataMemory::Direct(memory) | DataMemory::Fastmem(Fastmem { direct: memory, .. }),
            ) => {
                assert!(
                    memory.size() >= length,
                    "direct guest memory must be at least {length} bytes"
                );

                memory.base()
            }
            (requirement, _) => panic!("block expects {requirement:?} guest memory"),
        };

        let active = ActiveRun::new(ptr::from_ref(self).cast(), dispatch_block::<S>);
        let _guard = self.fastmem.as_ref().map(|_| active.enter());
        unsafe { (self.entry)(ptr::from_mut(state).cast(), memory_pointer) }
    }
}

pub struct Compiler<S> {
    guest: Guest,
    config: Config,
    pipeline: Pipeline,
    registers: Registers,
    arena: Rc<CodeArena>,
    trampolines: HashMap<(Trampoline, [usize; 3]), *const u8>,
    _state: PhantomData<fn(&mut S)>,
}

impl<S> Compiler<S> {
    pub fn new(guest: &Guest, config: Config) -> Result<Self, JitError> {
        let slots = &guest.layout.slots;

        for slot in slots {
            let end = slot.offset as usize + slot.ty.bits().div_ceil(8) as usize;

            if end > size_of::<S>() {
                return Err(JitError::Layout(slot.name));
            }
        }

        if matches!(config.access, MemoryAccess::Direct | MemoryAccess::Fastmem)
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

            let offset = i32::try_from(slot.offset)
                .map_err(|_| JitError::Pin("pinned slot offset exceeds signed displacement"))?;
            let slot = ContextSlot {
                offset,
                bits: slot.ty.bits(),
            };

            fields.push(PinnedField { slot, register });
        }

        Ok(Self {
            guest: guest.clone(),
            config,
            pipeline: Pipeline {
                optimizations: config.optimizations,
                lowerer: Lowerer::new(
                    CallingConvention::native(),
                    config.access,
                    config.memory_effects,
                    config.optimizations,
                    fields.clone(),
                ),
                ..Pipeline::default()
            },
            registers: Registers::standalone(fields),
            arena: Rc::new(CodeArena::new(config.arena_capacity)?),
            trampolines: HashMap::new(),
            _state: PhantomData,
        })
    }

    pub fn compile(
        &mut self,
        function: &Function,
        memory: &DataMemory<'_>,
    ) -> Result<Block<S>, JitError> {
        self.pipeline.run(&self.guest, &self.registers, function)?;

        let code = assemble_standalone(
            self.pipeline.machine(),
            &self.pipeline.allocation,
            CallingConvention::native(),
            &self.registers,
        )?;
        let length = code.bytes.len();
        let (entry, trampolines) = self.allocate_block(code.bytes, &code.patch_sites, memory)?;

        let fastmem = match (self.config.access, memory) {
            (MemoryAccess::Fastmem, DataMemory::Fastmem(fastmem)) => {
                let start = fastmem.direct.base() as usize;
                Some(start..start + fastmem.direct.size())
            }
            _ => None,
        };

        Ok(Block {
            entry: unsafe { std::mem::transmute::<*const u8, EntryPoint>(entry) },
            length,
            memory: self.memory_requirement(),
            patches: Patches::new(code.patch_sites, trampolines),
            faults: FaultState::default(),
            policy: FaultPolicy {
                threshold: self.config.fault_patch_threshold,
                page_table: None,
                scratch: None,
                memory: self.registers.memory,
            },
            fastmem,
            arena: Rc::clone(&self.arena),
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
        &mut self,
        bytes: Vec<u8>,
        sites: &[PatchSite],
        memory: &DataMemory<'_>,
    ) -> Result<(*const u8, Vec<TrampolineInstance>), JitError> {
        let mut trampolines = Vec::new();

        if let (MemoryAccess::Fastmem, DataMemory::Fastmem(fastmem), Some(memory)) =
            (self.config.access, memory, self.guest.memory)
        {
            let callbacks = &fastmem.callbacks;
            let identity = [
                callbacks.user_context as usize,
                callbacks.read as usize,
                callbacks.write as usize,
            ];

            for trampoline in collect_trampolines(sites) {
                let address = match self.trampolines.entry((trampoline, identity)) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let code = trampoline.generate(memory.endian, callbacks)?;
                        *entry.insert(self.arena.allocate(&code)?)
                    }
                };

                trampolines.push(TrampolineInstance {
                    trampoline,
                    address,
                });
            }
        }

        let entry = self.arena.allocate(&bytes)?;

        Ok((entry, trampolines))
    }

    fn compile_linked(
        &mut self,
        function: &Function,
        key: u64,
        registers: &Registers,
        environment: &mut LinkEnvironment<'_>,
        memory: &DataMemory<'_>,
    ) -> Result<LinkedBlock, JitError> {
        self.pipeline.run(&self.guest, registers, function)?;

        let code = assemble_linked(
            self.pipeline.machine(),
            &self.pipeline.allocation,
            CallingConvention::native(),
            registers,
            environment,
        )?;
        let length = code.bytes.len();
        let (entry, trampolines) = self.allocate_block(code.bytes, &code.patch_sites, memory)?;
        let links = &mut *environment.links;

        for edge in code.edges {
            let patch = Patch {
                displacement: unsafe { entry.add(edge.displacement) },
                unresolved: unsafe { entry.add(edge.unresolved) },
            };
            let target = links.entry(edge.target).or_default();
            let resolved = target.cell().entry.get();

            if !resolved.is_null() {
                patch
                    .apply(&self.arena, resolved)
                    .map_err(JitError::Patch)?;
            }

            target.incoming.push(patch);
        }

        let target = links.entry(key).or_default();

        for &patch in &target.incoming {
            patch.apply(&self.arena, entry).map_err(JitError::Patch)?;
        }

        target.cell().entry.set(entry);

        Ok(LinkedBlock {
            entry,
            length,
            required_memory: self.memory_requirement().length(),
            patches: Patches::new(code.patch_sites, trampolines),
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

pub struct Jit<'a, F: Frontend> {
    builder: BlockBuilder<F>,
    compiler: Compiler<F::State>,
    registers: Registers,
    lookup: HashMap<u64, LinkedBlock>,
    entries: BTreeMap<usize, u64>,
    faults: FaultState,
    dependencies: HashMap<CodeDependency, Vec<u64>>,
    block_dependencies: HashMap<u64, Vec<CodeDependency>>,
    empty: NonNull<EntryCell>,
    dispatch: NonNull<DispatchTable>,
    cells: SiteCells,
    ring: NonNull<ReturnRing>,
    links: LinkTable,
    enter: RunEntry,
    exit: *const u8,
    required_memory: usize,
    memory: DataMemory<'a>,
    poisoned: bool,
}

impl<'a, F: Frontend> Jit<'a, F> {
    pub fn new(frontend: F, config: Config, memory: DataMemory<'a>) -> Result<Self, JitError> {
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

        let empty = EntryCell::allocate();
        let table: Box<DispatchTable> = Box::new(std::array::from_fn(|_| {
            DispatchEntry::empty(empty.as_ptr())
        }));

        Ok(Self {
            builder: BlockBuilder::new(frontend, config.max_block_instructions, optimizations),
            compiler,
            registers,
            lookup: HashMap::new(),
            entries: BTreeMap::new(),
            faults: FaultState::default(),
            dependencies: HashMap::new(),
            block_dependencies: HashMap::new(),
            empty,
            dispatch: NonNull::from(Box::leak(table)),
            cells: SiteCells::default(),
            ring: ReturnRing::allocate(empty.as_ptr()),
            links: HashMap::new(),
            enter,
            exit,
            required_memory: 0,
            memory,
            poisoned: false,
        })
    }

    pub fn frontend(&self) -> &F {
        self.builder.frontend()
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
        let arena = &self.compiler.arena;
        let block = self
            .entries
            .range(..=address)
            .next_back()
            .and_then(|(_, key)| self.lookup.get(key))
            .filter(|block| block.contains(instruction_address));

        if let Some(block) = block {
            let offset = address - block.entry as usize;

            return self.faults.handle_site(
                &block.patches,
                block.entry,
                offset,
                arena,
                self.policy(),
            );
        }

        self.faults
            .handle_stub(instruction_address, arena)
            .unwrap_or(Err(FaultError::MissingBlock))
    }

    fn policy(&self) -> FaultPolicy {
        let page_table = match &self.memory {
            DataMemory::Fastmem(memory) => memory.page_table,
            _ => None,
        };

        FaultPolicy {
            threshold: self.compiler.config.fault_patch_threshold,
            page_table,
            scratch: self.registers.stub_scratch,
            memory: self.registers.memory,
        }
    }

    pub fn fault_statistics(&self) -> FaultStatistics {
        self.faults.statistics()
    }

    fn dispatch_entry(&self, key: u64) -> &DispatchEntry {
        let table = unsafe { self.dispatch.as_ref() };
        &table[((key >> self.compiler.config.dispatch_shift) ^ (key >> link::KEY_MIX_SHIFT))
            as usize
            % DISPATCH_SLOTS]
    }

    pub fn run(
        &mut self,
        code: &dyn GuestMem,
        at: F::Location,
        state: &mut F::State,
    ) -> Result<(), JitError> {
        let mut location = at;

        loop {
            let Some(missing) = self.run_cached(location, state)? else {
                return Ok(());
            };
            self.precompile(code, missing)?;
            location = missing;
        }
    }

    pub fn run_cached(
        &mut self,
        at: F::Location,
        state: &mut F::State,
    ) -> Result<Option<F::Location>, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        let (memory, memory_limit) = match (self.compiler.config.access, &self.memory) {
            (
                MemoryAccess::Direct | MemoryAccess::Fastmem,
                DataMemory::Direct(memory) | DataMemory::Fastmem(Fastmem { direct: memory, .. }),
            ) => (memory.base(), memory.size()),
            (MemoryAccess::Callbacks, DataMemory::Callbacks(callbacks)) => {
                (ptr::from_ref(callbacks).cast_mut().cast(), 1)
            }
            _ => (ptr::null_mut(), 0),
        };
        let key = at.key();
        let dispatch = self.dispatch_entry(key);
        let entry = if dispatch.tag.get() == key {
            unsafe { (*dispatch.link.get()).entry.get() }
        } else {
            ptr::null()
        };

        if entry.is_null() {
            return Ok(Some(at));
        }

        if self.required_memory > memory_limit {
            return Err(JitError::Memory(key));
        }

        let mut context = RunContext {
            next: key,
            status: link::CONTINUE,
            exit: self.exit,
            dispatch: self.dispatch.as_ptr().cast(),
        };
        let enter = self.enter;
        let active = ActiveRun::new(ptr::from_ref(self).cast(), dispatch_jit::<F>);
        let guard = matches!(self.memory, DataMemory::Fastmem(_)).then(|| active.enter());
        unsafe { enter(ptr::from_mut(state).cast(), memory, &mut context, entry) };
        drop(guard);

        if context.status == link::EXIT {
            return Ok(None);
        }

        let next = F::Location::from_key(context.next);
        self.builder.frontend().write_location(state, next);

        Ok(Some(next))
    }

    #[cold]
    #[inline(never)]
    fn miss(&mut self, code: &dyn GuestMem, key: u64) -> Result<Compilation, JitError> {
        let mut outcome = Compilation::default();

        if !self.lookup.contains_key(&key) {
            let block = self
                .builder
                .build(code, F::Location::from_key(key))
                .ok_or(JitError::Translate(key))?;
            let dependencies = block.dependencies;

            let mut environment = LinkEnvironment {
                linking: self.compiler.config.linking,
                links: &mut self.links,
                cells: &mut self.cells,
                ring: self.ring.as_ptr(),
                empty: self.empty.as_ptr(),
                dispatch_shift: self.compiler.config.dispatch_shift,
            };

            let compiled = self
                .compiler
                .compile_linked(
                    block.function,
                    key,
                    &self.registers,
                    &mut environment,
                    &self.memory,
                )
                .inspect_err(|error| {
                    if matches!(error, JitError::Patch(_)) {
                        self.poisoned = true;
                    }
                })?;

            self.required_memory = self.required_memory.max(compiled.required_memory);

            for &dependency in &dependencies {
                let blocks = self.dependencies.entry(dependency).or_default();

                if blocks.is_empty() {
                    outcome.activated_dependencies.push(dependency);
                }

                blocks.push(key);
            }

            if !dependencies.is_empty() {
                self.block_dependencies.insert(key, dependencies);
            }

            let entry = compiled.entry;
            self.entries.insert(entry as usize, key);
            self.lookup.insert(key, compiled);
            outcome.compiled = true;
        }

        let link = self.links.entry(key).or_default().entry.as_ptr();
        let dispatch = self.dispatch_entry(key);
        dispatch.tag.set(key);
        dispatch.link.set(link);

        Ok(outcome)
    }

    pub fn block_count(&self) -> usize {
        self.lookup.len()
    }

    pub fn precompile(
        &mut self,
        code: &dyn GuestMem,
        at: F::Location,
    ) -> Result<Compilation, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        self.miss(code, at.key())
    }

    pub fn code(&self, at: F::Location) -> Option<&[u8]> {
        let block = self.lookup.get(&at.key())?;

        Some(unsafe { std::slice::from_raw_parts(block.entry, block.length) })
    }

    pub fn locations(&self) -> impl Iterator<Item = F::Location> + '_ {
        self.lookup.keys().map(|&key| F::Location::from_key(key))
    }

    pub fn listing(&mut self, code: &dyn GuestMem, at: F::Location) -> Result<Listing, JitError> {
        self.precompile(code, at)?;

        let guest = &self.compiler.guest;
        let block = self
            .builder
            .build(code, at)
            .ok_or(JitError::Translate(at.key()))?;
        let gir = block.function.display(&guest.host_functions).to_string();

        let machine = self
            .compiler
            .pipeline
            .lowerer
            .lower(block.function, guest)?;
        crate::passes::optimize(machine, self.compiler.config.optimizations);
        let mir = machine.to_string();

        let code = self.code(at).unwrap_or_default().to_vec();

        Ok(Listing { gir, mir, code })
    }

    pub fn invalidate(&mut self, at: F::Location) -> Result<Invalidation<F::Location>, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        let key = at.key();
        let mut outcome = Invalidation::default();

        if let Some(link) = self.links.get_mut(&key) {
            for &patch in &link.incoming {
                patch
                    .apply(&self.compiler.arena, patch.unresolved)
                    .map_err(|error| {
                        self.poisoned = true;
                        JitError::Patch(error)
                    })?;
            }

            link.cell().entry.set(ptr::null());
        }

        if let Some(block) = self.lookup.remove(&key) {
            outcome.locations.push(at);
            self.entries.remove(&(block.entry as usize));
            self.faults.forget(&block.patches);
        }

        for page in self.block_dependencies.remove(&key).unwrap_or_default() {
            let Entry::Occupied(mut blocks) = self.dependencies.entry(page) else {
                continue;
            };

            blocks.get_mut().retain(|&block| block != key);

            if blocks.get().is_empty() {
                blocks.remove();
                outcome.released_dependencies.push(page);
            }
        }

        let dispatch = self.dispatch_entry(key);

        if dispatch.tag.get() == key {
            dispatch.reset(self.empty.as_ptr());
        }

        Ok(outcome)
    }

    pub fn invalidate_dependency(
        &mut self,
        dependency: CodeDependency,
    ) -> Result<Invalidation<F::Location>, JitError> {
        let keys = self
            .dependencies
            .get(&dependency)
            .cloned()
            .unwrap_or_default();
        self.invalidate_keys(keys)
    }

    pub fn retain_dependencies(
        &mut self,
        mut keep: impl FnMut(CodeDependency) -> bool,
    ) -> Result<Invalidation<F::Location>, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        let mut stale = Vec::new();

        for (&dependency, blocks) in &self.dependencies {
            if !keep(dependency) {
                stale.extend_from_slice(blocks);
            }
        }

        stale.sort_unstable();
        stale.dedup();
        self.invalidate_keys(stale)
    }

    fn invalidate_keys(&mut self, keys: Vec<u64>) -> Result<Invalidation<F::Location>, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        let mut outcome = Invalidation::default();

        for key in keys {
            let removed = self.invalidate(F::Location::from_key(key))?;
            outcome.locations.extend(removed.locations);
            outcome
                .released_dependencies
                .extend(removed.released_dependencies);
        }

        Ok(outcome)
    }

    pub fn clear(&mut self) -> Result<Invalidation<F::Location>, JitError> {
        let arena = Rc::new(CodeArena::new(self.compiler.config.arena_capacity)?);
        let (enter, exit) = create_trampoline(&arena, &self.registers)?;
        let empty = self.empty.as_ptr();

        let outcome = Invalidation {
            locations: self.locations().collect(),
            released_dependencies: self.dependencies.keys().copied().collect(),
        };

        self.lookup.clear();
        self.entries.clear();
        self.faults.clear();
        self.dependencies.clear();
        self.block_dependencies.clear();

        for entry in unsafe { self.dispatch.as_ref() } {
            entry.reset(empty);
        }

        unsafe { self.ring.as_ref() }.reset(empty);
        self.cells.clear();
        self.links.clear();
        self.compiler.arena = arena;
        self.compiler.trampolines.clear();
        self.enter = enter;
        self.exit = exit;
        self.required_memory = 0;
        self.poisoned = false;

        Ok(outcome)
    }
}

impl<F: Frontend> Drop for Jit<'_, F> {
    fn drop(&mut self) {
        self.links.clear();
        self.cells.clear();

        unsafe {
            drop(Box::from_raw(self.dispatch.as_ptr()));
            drop(Box::from_raw(self.ring.as_ptr()));
            drop(Box::from_raw(self.empty.as_ptr()));
        }
    }
}

fn dispatch_jit<F: Frontend>(
    context: *const (),
    instruction: *const u8,
    address: *const u8,
) -> Result<FaultResult, FaultError> {
    unsafe { &*context.cast::<Jit<'_, F>>() }.handle_fault(instruction, address)
}

fn dispatch_block<S>(
    context: *const (),
    instruction: *const u8,
    address: *const u8,
) -> Result<FaultResult, FaultError> {
    unsafe { &*context.cast::<Block<S>>() }.handle_fault(instruction, address)
}
