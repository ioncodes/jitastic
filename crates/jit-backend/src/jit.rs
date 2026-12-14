use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::rc::Rc;

use jit_gir::{
    BlockBuilder, CodeDependency, Effects, Frontend, Function, Guest, GuestMem, Location,
    Optimizations, SlotLayout, SlotSet, Type,
};
use jit_mir::{Allocation, AllocationError, LocalAllocator, MachineFunction};
use jit_rt::{CodeArena, DataMemory, Fastmem, MemoryAccess};

use crate::fault::{FaultPolicy, FaultState, Patches};
use crate::link::{
    self, DISPATCH_SLOTS, DispatchEntry, DispatchTable, EntryCell, EntryPoint, LinkEnvironment,
    LinkTable, LinkedEntry, Patch, Registers, Relocation, ReturnRing, RunContext, RunEntry,
    SiteCells,
};
use crate::patch::{FaultError, FaultStatistics};
use crate::{
    AssemblyError, Backend, ContextSlot, FaultResult, LowerError, PatchSite, PinnedField,
    Trampoline, TrampolineInstance, collect_trampolines,
};

/// The outcome of [`Jit::precompile`].
#[derive(Debug, Default)]
pub struct Compilation {
    /// Whether a new block was compiled. It is false when the block was already cached.
    pub compiled: bool,
    /// Dependencies that no cached block had before this compilation.
    ///
    /// These are the dependencies a caller starts watching for writes, for example by write
    /// protecting their pages.
    pub activated_dependencies: Vec<CodeDependency>,
}

/// The blocks and dependencies an invalidation or [`Jit::clear`] removed.
#[derive(Debug)]
pub struct Invalidation<L> {
    /// Locations of the blocks that were removed from the cache.
    pub locations: Vec<L>,
    /// Dependencies that no cached block has anymore and need no further watching.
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

/// Settings for a [`Compiler`] or [`Jit`].
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Config {
    /// How generated code reaches guest memory. Defaults to [`MemoryAccess::Direct`].
    ///
    /// The [`DataMemory`] passed at compile and run time must use the matching variant.
    pub access: MemoryAccess,
    /// Right shift applied to a location key before it indexes the dispatch table. Defaults to 0.
    ///
    /// Set it to the log2 of the guest instruction alignment so that aligned locations spread over
    /// the whole table.
    pub dispatch_shift: u32,
    /// How many faults a fastmem access may redirect to the callbacks before its code is rewritten.
    /// Defaults to 0.
    ///
    /// The count is kept per access. With 0 the first fault rewrites the access.
    pub fault_patch_threshold: u32,
    /// Whether [`Jit`] blocks jump to each other directly instead of returning to the dispatcher.
    /// Defaults to true.
    pub linking: bool,
    /// Size of the executable code arena in bytes, rounded up to whole pages. Defaults to 16 MiB.
    ///
    /// Compilation fails with [`JitError::Arena`] once the arena is full.
    pub arena_capacity: usize,
    /// Maximum number of guest instructions a [`Jit`] translates into one block. Defaults to 64.
    ///
    /// It must not be zero. [`Compiler`] ignores it.
    pub max_block_instructions: usize,
    /// Guest slots the memory callbacks may read or write, and whether they may exit. Defaults to
    /// [`Effects::ALL`].
    ///
    /// Only used with [`MemoryAccess::Callbacks`] and [`MemoryAccess::Fastmem`].
    pub memory_effects: Effects,
    /// Slots kept in host registers instead of the guest state while generated code runs. Defaults
    /// to none.
    ///
    /// Each slot must be a full width `I32` or `I64` slot that overlaps no other slot, and the
    /// backend limits how many can be pinned. See [`PinError`].
    pub pinned: SlotSet,
    pub optimizations: Optimizations,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            access: MemoryAccess::Direct,
            dispatch_shift: 0,
            fault_patch_threshold: 0,
            linking: true,
            arena_capacity: 16 << 20,
            max_block_instructions: 64,
            memory_effects: Effects::ALL,
            pinned: SlotSet::empty(),
            optimizations: Optimizations::default(),
        }
    }
}

/// An error from creating, compiling or running a [`Compiler`] or [`Jit`].
#[derive(Debug)]
pub enum JitError {
    /// The code arena could not be mapped or written, or it is full.
    Arena(io::Error),
    /// Rewriting already emitted code failed.
    ///
    /// The [`Jit`] then refuses to run or change its cache until [`Jit::clear`] is called.
    Patch(io::Error),
    /// An earlier [`JitError::Patch`] left the cache unusable. Call [`Jit::clear`] to recover.
    CacheUnavailable,
    /// The named slot lies outside the state type.
    Layout(&'static str),
    /// The guest address space does not fit the host address space, which `Direct` and `Fastmem`
    /// access require.
    AddressSpace,
    Pin(PinError),
    /// The guest memory buffer is smaller than the address space plus the widest access of the
    /// compiled blocks.
    ///
    /// Holds the key of the location that was about to run.
    Memory(u64),
    /// The frontend decoded no instruction at the location with this key.
    Translate(u64),
    Lower(LowerError),
    Allocate(AllocationError),
    Assemble(AssemblyError),
}

/// Why a guest slot cannot be pinned to a host register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinError {
    OutOfRange,
    /// More slots are pinned than the backend has registers for.
    TooMany,
    /// The slot is not a full width `I32` or `I64` slot.
    Type,
    Overlap,
    /// The slot offset does not fit a signed 32 bit displacement.
    Offset,
}

impl fmt::Display for PinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OutOfRange => "pinned slot is out of range",
            Self::TooMany => "too many pinned slots",
            Self::Type => "pinned slot must be I32 or I64",
            Self::Overlap => "pinned slot overlaps another slot",
            Self::Offset => "pinned slot offset exceeds signed displacement",
        })
    }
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
    successors: Vec<u64>,
}

impl LinkedBlock {
    fn contains(&self, address: *const u8) -> bool {
        let start = self.entry as usize;
        let address = address as usize;

        address >= start && address - start < self.length
    }
}

fn create_trampoline<B: Backend>(
    arena: &CodeArena,
    registers: &Registers<B>,
) -> Result<(RunEntry, *const u8), JitError> {
    let (code, exit) = B::entry_trampoline(registers)?;
    let entry = arena.allocate(&code)?;

    Ok(unsafe {
        (
            std::mem::transmute::<*const u8, RunEntry>(entry),
            entry.add(exit),
        )
    })
}

struct Pipeline<B: Backend> {
    optimizations: Optimizations,
    lowerer: B::Lowerer,
    allocator: LocalAllocator,
    allocation: Allocation,
}

impl<B: Backend> Pipeline<B> {
    fn run(
        &mut self,
        guest: &Guest,
        registers: &Registers<B>,
        function: &Function,
    ) -> Result<(), JitError> {
        #[cfg(feature = "verify-ir")]
        jit_gir::verify(function, guest).expect("invalid GIR");

        let machine = B::lower(&mut self.lowerer, function, guest)?;
        B::optimize(machine, self.optimizations);

        self.allocator
            .allocate(machine, &registers.allocatable, &mut self.allocation)?;

        Ok(())
    }

    fn machine(&self) -> &MachineFunction<B::Instruction> {
        B::lowered(&self.lowerer)
    }
}

/// The GIR, MIR and machine code of one block, returned by [`Jit::listing`].
#[derive(Clone, Debug, Default)]
pub struct Listing {
    pub gir: String,
    pub mir: String,
    pub code: Vec<u8>,
}

/// A function compiled by [`Compiler::compile`] that runs on a state of type `S`.
///
/// It keeps the code arena alive and may outlive its compiler.
pub struct Block<B: Backend, S> {
    entry: EntryPoint,
    length: usize,
    memory: Requirement,
    patches: Patches,
    faults: FaultState<B>,
    policy: FaultPolicy,
    fastmem: Option<Range<usize>>,
    arena: Rc<CodeArena>,
    _state: PhantomData<fn(&mut S)>,
}

impl<B: Backend, S> Block<B, S> {
    pub fn code(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.entry as *const u8, self.length) }
    }

    /// Handles a fault raised by a fastmem access in this block.
    ///
    /// Call it from the fault handler with the faulting instruction and data addresses and apply
    /// the returned [`FaultResult`] to the faulting thread. Returns [`FaultResult::NotOurs`] if the
    /// instruction is not in this block.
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

    /// Runs the block on `state`.
    ///
    /// `memory` is only read if the block accesses guest memory.
    ///
    /// # Panics
    ///
    /// Panics if the block accesses guest memory and `memory` does not match the access mode of the
    /// config, or if a `Direct` or `Fastmem` buffer is smaller than the address space plus the
    /// widest access.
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

        unsafe { (self.entry)(ptr::from_mut(state).cast(), memory_pointer) }
    }
}

/// Compiles single GIR functions into [`Block`]s that run on a state of type `S`.
pub struct Compiler<B: Backend, S> {
    guest: Guest,
    config: Config,
    pipeline: Pipeline<B>,
    registers: Registers<B>,
    arena: Rc<CodeArena>,
    trampolines: HashMap<(Trampoline, [usize; 3]), *const u8>,
    _state: PhantomData<fn(&mut S)>,
}

impl<B: Backend, S> Compiler<B, S> {
    /// Creates a compiler for `guest`.
    ///
    /// Fails if a slot lies outside `S`, a pinned slot is invalid, the guest address space is too
    /// large for the access mode, or the code arena cannot be mapped.
    pub fn new(guest: &Guest, config: Config) -> Result<Self, JitError> {
        unsafe { Self::with_state_size(guest, config, size_of::<S>()) }
    }

    /// Creates a compiler for a state type that is `state_size` bytes long.
    ///
    /// # Safety
    ///
    /// Blocks access the state through its slot offsets, so every state that
    /// a block runs on must be at least `state_size` bytes long.
    pub unsafe fn with_state_size(
        guest: &Guest,
        config: Config,
        state_size: usize,
    ) -> Result<Self, JitError> {
        let slots = &guest.layout.slots;

        for slot in slots {
            let end = slot.offset as usize + slot.size as usize;

            if end > state_size {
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
                .ok_or(JitError::Pin(PinError::OutOfRange))?;
            let register = *B::PINNED_REGISTERS
                .get(fields.len())
                .ok_or(JitError::Pin(PinError::TooMany))?;

            if !matches!(slot.ty, Type::I32 | Type::I64) || slot.is_narrow() {
                return Err(JitError::Pin(PinError::Type));
            }

            if overlaps(slots, id.index()) {
                return Err(JitError::Pin(PinError::Overlap));
            }

            let offset = i32::try_from(slot.offset).map_err(|_| JitError::Pin(PinError::Offset))?;
            let slot = ContextSlot {
                offset,
                bits: slot.ty.bits(),
            };

            fields.push(PinnedField { slot, register });
        }

        let patch_memory = matches!(config.access, MemoryAccess::Fastmem);
        let registers = Registers::standalone(fields.clone(), patch_memory);

        Ok(Self {
            guest: guest.clone(),
            config,
            pipeline: Pipeline {
                optimizations: config.optimizations,
                lowerer: B::lowerer(
                    guest,
                    config.access,
                    config.memory_effects,
                    config.optimizations,
                    fields,
                ),
                allocator: LocalAllocator::default(),
                allocation: Allocation::default(),
            },
            registers,
            arena: Rc::new(CodeArena::new(config.arena_capacity)?),
            trampolines: HashMap::new(),
            _state: PhantomData,
        })
    }

    /// Compiles `function` into a block.
    ///
    /// `memory` is only read in `Fastmem` mode, where its callbacks handle the accesses that fault.
    pub fn compile(
        &mut self,
        function: &Function,
        memory: &DataMemory<'_>,
    ) -> Result<Block<B, S>, JitError> {
        self.pipeline.run(&self.guest, &self.registers, function)?;

        let code = B::assemble(
            self.pipeline.machine(),
            &self.pipeline.allocation,
            &self.registers,
            None,
        )?;
        let length = code.bytes.len();
        let arena = Rc::clone(&self.arena);
        let (entry, trampolines) = arena
            .batch(|| self.allocate_block(code.bytes, &code.patch_sites, memory))
            .map_err(JitError::Arena)??;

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
            },
            fastmem,
            arena: Rc::clone(&self.arena),
            _state: PhantomData,
        })
    }

    /// The MIR of the most recently compiled function.
    pub fn machine(&self) -> &MachineFunction<B::Instruction> {
        self.pipeline.machine()
    }

    fn memory_requirement(&self) -> Requirement {
        match (
            self.pipeline.lowerer.access_size,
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
                        let code = B::memory_trampoline(
                            &trampoline,
                            memory.endian,
                            callbacks,
                            &self.registers.fields,
                        )?;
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
        registers: &Registers<B>,
        environment: &mut LinkEnvironment<'_>,
        memory: &DataMemory<'_>,
    ) -> Result<LinkedBlock, JitError> {
        self.pipeline.run(&self.guest, registers, function)?;

        let code = B::assemble(
            self.pipeline.machine(),
            &self.pipeline.allocation,
            registers,
            Some(environment),
        )?;
        let length = code.bytes.len();
        let arena = Rc::clone(&self.arena);

        // The new block and every link patch share one batch because none of
        // them runs before this returns.
        let (entry, trampolines, successors) = arena
            .batch(|| {
                let (entry, trampolines) =
                    self.allocate_block(code.bytes, &code.patch_sites, memory)?;
                let successors = self.link(entry, key, code.edges, environment)?;

                Ok::<_, JitError>((entry, trampolines, successors))
            })
            .map_err(JitError::Patch)??;

        Ok(LinkedBlock {
            entry,
            length,
            required_memory: self.memory_requirement().length(),
            patches: Patches::new(code.patch_sites, trampolines),
            successors,
        })
    }

    /// Points the edges of the block at `entry` to their resolved targets and
    /// the edges into it to `entry`, returning its distinct successors.
    fn link(
        &self,
        entry: *const u8,
        key: u64,
        edges: Vec<Relocation>,
        environment: &mut LinkEnvironment<'_>,
    ) -> Result<Vec<u64>, JitError> {
        let links = &mut *environment.links;
        let mut successors = Vec::with_capacity(edges.len());

        for edge in edges {
            if !successors.contains(&edge.target) {
                successors.push(edge.target);
            }

            let patch = Patch {
                displacement: unsafe { entry.add(edge.displacement) },
                unresolved: unsafe { entry.add(edge.unresolved) },
            };
            let target = links.entry(edge.target).or_default();
            let resolved = target.cell().entry.get();

            if !resolved.is_null() {
                patch
                    .apply::<B>(&self.arena, resolved)
                    .map_err(JitError::Patch)?;
            }

            target.incoming.push(patch);
        }

        let target = links.entry(key).or_default();

        for &patch in &target.incoming {
            patch
                .apply::<B>(&self.arena, entry)
                .map_err(JitError::Patch)?;
        }

        target.cell().entry.set(entry);

        Ok(successors)
    }
}

fn overlaps(slots: &[SlotLayout], index: usize) -> bool {
    let slot = &slots[index];
    let start = slot.offset;
    let end = start + slot.size;

    slots.iter().enumerate().any(|(other_index, other)| {
        let other_end = other.offset + other.size;

        other_index != index && start < other_end && other.offset < end
    })
}

/// Translates, compiles, caches and links guest blocks on demand and runs them.
///
/// `'a` is the lifetime of the guest memory buffer.
pub struct Jit<'a, B: Backend, F: Frontend> {
    builder: BlockBuilder<F>,
    compiler: Compiler<B, F::State>,
    registers: Registers<B>,
    lookup: HashMap<u64, LinkedBlock>,
    entries: BTreeMap<usize, u64>,
    faults: FaultState<B>,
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

impl<'a, B: Backend, F: Frontend> Jit<'a, B, F> {
    /// Creates a JIT that translates guest code with `frontend` and runs it on `memory`.
    ///
    /// Fails like [`Compiler::new`].
    ///
    /// # Panics
    ///
    /// Panics if [`Config::max_block_instructions`] is zero.
    pub fn new(frontend: F, config: Config, memory: DataMemory<'a>) -> Result<Self, JitError> {
        unsafe { Self::with_state_size(frontend, config, memory, size_of::<F::State>()) }
    }

    /// Creates a JIT for a state type that is `state_size` bytes long.
    ///
    /// # Safety
    ///
    /// Blocks access the state through its slot offsets, so every state that
    /// the JIT runs on must be at least `state_size` bytes long.
    pub unsafe fn with_state_size(
        frontend: F,
        config: Config,
        memory: DataMemory<'a>,
        state_size: usize,
    ) -> Result<Self, JitError> {
        let compiler = unsafe { Compiler::with_state_size(frontend.guest(), config, state_size)? };
        let registers = Registers::linked(
            compiler.registers.fields.clone(),
            compiler.registers.patch_memory,
        )?;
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

    /// Handles a fault raised by a fastmem access in generated code.
    ///
    /// Call it from the fault handler of the thread that runs the JIT, with the faulting
    /// instruction and data addresses, and apply the returned [`FaultResult`] to that thread.
    /// Returns [`FaultResult::NotOurs`] if the instruction is not in the code arena.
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

    fn cached_entry(&self, key: u64) -> LinkedEntry {
        let dispatch = self.dispatch_entry(key);

        if dispatch.tag.get() == key {
            unsafe { (*dispatch.link.get()).entry.get() }
        } else {
            ptr::null()
        }
    }

    /// Runs from `at` until a block exits, compiling blocks from `code` as execution reaches them.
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

    /// Runs from `at` using only blocks that are already compiled.
    ///
    /// Returns `None` once a block exits, or the first location without a compiled block. When
    /// execution stopped at that location it has also been written to `state` with the frontend.
    /// Fails with [`JitError::Memory`] if the guest memory is too small for the cached blocks.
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
        let entry = self.cached_entry(key);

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
            ring: self.ring.as_ptr(),
        };
        let enter = self.enter;
        unsafe { enter(ptr::from_mut(state).cast(), memory, &mut context, entry) };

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
                key,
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

    /// Compiles the block at `at` from `code` unless it is cached, and makes it reachable from the
    /// dispatcher.
    pub fn precompile(
        &mut self,
        code: &dyn GuestMem,
        at: F::Location,
    ) -> Result<Compilation, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        let key = at.key();

        if !self.cached_entry(key).is_null() {
            return Ok(Compilation::default());
        }

        self.miss(code, key)
    }

    pub fn code(&self, at: F::Location) -> Option<&[u8]> {
        let block = self.lookup.get(&at.key())?;

        Some(unsafe { std::slice::from_raw_parts(block.entry, block.length) })
    }

    /// Locations the cached block at `at` jumps to directly. Empty if `at` is not cached.
    pub fn successors(&self, at: F::Location) -> impl Iterator<Item = F::Location> + '_ {
        self.lookup
            .get(&at.key())
            .into_iter()
            .flat_map(|block| block.successors.iter())
            .map(|&key| F::Location::from_key(key))
    }

    pub fn locations(&self) -> impl Iterator<Item = F::Location> + '_ {
        self.lookup.keys().map(|&key| F::Location::from_key(key))
    }

    /// Compiles the block at `at` if needed and returns its GIR, MIR and machine code.
    ///
    /// The GIR and MIR come from translating `code` again, so they reflect its current contents.
    pub fn listing(&mut self, code: &dyn GuestMem, at: F::Location) -> Result<Listing, JitError> {
        self.precompile(code, at)?;

        let guest = &self.compiler.guest;
        let block = self
            .builder
            .build(code, at)
            .ok_or(JitError::Translate(at.key()))?;
        let gir = block.function.display(&guest.host_functions).to_string();

        let machine = B::lower(&mut self.compiler.pipeline.lowerer, block.function, guest)?;
        B::optimize(machine, self.compiler.config.optimizations);
        let mir = machine.to_string();

        let code = self.code(at).unwrap_or_default().to_vec();

        Ok(Listing { gir, mir, code })
    }

    /// Removes the block at `at` from the cache and unlinks the blocks that jump to it.
    ///
    /// The next time execution reaches `at` the block is translated again. A failed unlink returns
    /// [`JitError::Patch`] and leaves the cache unusable until [`Jit::clear`].
    pub fn invalidate(&mut self, at: F::Location) -> Result<Invalidation<F::Location>, JitError> {
        if self.poisoned {
            return Err(JitError::CacheUnavailable);
        }

        let arena = Rc::clone(&self.compiler.arena);

        arena
            .batch(|| self.invalidate_batched(at))
            .map_err(JitError::Patch)
            .flatten()
            .inspect_err(|error| {
                if matches!(error, JitError::Patch(_)) {
                    self.poisoned = true;
                }
            })
    }

    fn invalidate_batched(
        &mut self,
        at: F::Location,
    ) -> Result<Invalidation<F::Location>, JitError> {
        let key = at.key();
        let mut outcome = Invalidation::default();

        if let Some(link) = self.links.get_mut(&key) {
            for &patch in &link.incoming {
                patch
                    .apply::<B>(&self.compiler.arena, patch.unresolved)
                    .map_err(JitError::Patch)?;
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

    /// Invalidates every block that depends on `dependency`, like [`Jit::invalidate`].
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

    /// Invalidates every block that depends on a dependency for which `keep` returns false, like
    /// [`Jit::invalidate`].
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

        let arena = Rc::clone(&self.compiler.arena);

        // Nothing runs while blocks are invalidated, so their patches share
        // one batch.
        arena
            .batch(|| {
                let mut outcome = Invalidation::default();

                for key in keys {
                    let removed = self.invalidate(F::Location::from_key(key))?;
                    outcome.locations.extend(removed.locations);
                    outcome
                        .released_dependencies
                        .extend(removed.released_dependencies);
                }

                Ok(outcome)
            })
            .map_err(JitError::Patch)
            .flatten()
            .inspect_err(|error| {
                if matches!(error, JitError::Patch(_)) {
                    self.poisoned = true;
                }
            })
    }

    /// Removes every block and replaces the code arena with a new one.
    ///
    /// This also recovers from [`JitError::CacheUnavailable`]. Fault statistics are kept.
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

impl<B: Backend, F: Frontend> Drop for Jit<'_, B, F> {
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
