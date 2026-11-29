use std::cell::Cell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::ptr;

use jit_gir::{
    BlockBuilder, CodeDependency, Effects, Frontend, Function, Guest, GuestMem, Location, Opcode,
    Optimizations, SlotSet,
};
use jit_rt::{DataMemory, MemoryAccess, PageTable};

use crate::lower::{
    Access, CONTINUE, DISPATCH_ENTRY_SHIFT, DISPATCH_SLOT_OFFSET, DISPATCH_SLOTS, EXIT,
    KEY_MIX_SHIFT, Linkage, LowerError, Lowerer,
};
use crate::module;
use crate::runtime::Runtime;

const EMPTY_TAG: u64 = u64::MAX;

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
    pub dispatch_shift: u32,
    pub fault_patch_threshold: u32,
    pub linking: bool,
    pub arena_capacity: usize,
    pub max_block_instructions: usize,
    pub memory_effects: Effects,
    pub pinned: SlotSet,
    pub optimizations: Optimizations,
    pub store_page_table: Option<PageTable>,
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
            store_page_table: None,
        }
    }
}

#[derive(Debug)]
pub enum JitError {
    Layout(&'static str),
    AddressSpace,
    Memory(&'static str),
    Translate(u64),
    Lower(LowerError),
    Runtime(String),
}

impl fmt::Display for JitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(slot) => write!(f, "guest slot {slot} lies outside the state type"),
            Self::AddressSpace => f.write_str("guest address space is too large for direct access"),
            Self::Memory(reason) => write!(f, "unsupported guest memory: {reason}"),
            Self::Translate(key) => write!(f, "cannot translate guest code at location 0x{key:x}"),
            Self::Lower(error) => error.fmt(f),
            Self::Runtime(error) => write!(f, "wasm runtime error: {error}"),
        }
    }
}

impl std::error::Error for JitError {}

impl From<LowerError> for JitError {
    fn from(error: LowerError) -> Self {
        Self::Lower(error)
    }
}

impl From<String> for JitError {
    fn from(error: String) -> Self {
        Self::Runtime(error)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Listing {
    pub gir: String,
    pub mir: String,
    pub code: Vec<u8>,
}

#[repr(C)]
struct DispatchEntry {
    tag: Cell<u64>,
    slot: Cell<u32>,
}

impl DispatchEntry {
    fn empty() -> Self {
        Self {
            tag: Cell::new(EMPTY_TAG),
            slot: Cell::new(0),
        }
    }

    fn reset(&self) {
        self.tag.set(EMPTY_TAG);
        self.slot.set(0);
    }
}

struct CompiledBlock {
    slot: u32,
    code: Vec<u8>,
    successors: Vec<u64>,
}

type BlockEntry = unsafe extern "C" fn(*mut u8, u64) -> u64;

fn access(config: &Config, guest: &Guest, memory: &DataMemory<'_>) -> Result<Access, JitError> {
    let Some(layout) = guest.memory else {
        return Ok(Access::None);
    };

    if !matches!(config.access, MemoryAccess::Callbacks) && layout.address_bits as u32 > u32::BITS {
        return Err(JitError::AddressSpace);
    }

    let access = match (config.access, memory) {
        (MemoryAccess::Callbacks, DataMemory::Callbacks(callbacks)) => {
            Access::Callbacks(*callbacks)
        }
        (MemoryAccess::Direct, DataMemory::Direct(direct)) => {
            Access::Direct(direct.base() as usize as u32)
        }
        (MemoryAccess::Fastmem, DataMemory::Fastmem(fastmem)) => {
            let loads = fastmem
                .page_table
                .ok_or(JitError::Memory("fastmem needs a page table"))?;

            Access::PageTable {
                callbacks: fastmem.callbacks,
                loads,
                stores: config.store_page_table.unwrap_or(loads),
            }
        }
        (_, DataMemory::None) => Access::None,
        _ => {
            return Err(JitError::Memory(
                "data memory does not match the access mode",
            ));
        }
    };

    Ok(access)
}

struct Compiler {
    guest: Guest,
    config: Config,
    lowerer: Lowerer,
    runtime: Runtime,
    links: HashMap<u64, u32>,
}

impl Compiler {
    fn link(&mut self, key: u64) -> Result<u32, JitError> {
        match self.links.entry(key) {
            Entry::Occupied(entry) => Ok(*entry.get()),
            Entry::Vacant(entry) => Ok(*entry.insert(self.runtime.allocate()?)),
        }
    }

    fn compile(&mut self, function: &Function, key: u64) -> Result<CompiledBlock, JitError> {
        #[cfg(feature = "verify-ir")]
        jit_gir::verify(function, &self.guest).expect("invalid GIR");

        if self.config.linking {
            for instruction in &function.instructions {
                if !matches!(instruction.opcode, Opcode::Jump | Opcode::JumpIf) {
                    continue;
                }

                let Some(target) = function.jump_target(instruction) else {
                    continue;
                };

                self.link(target)?;
            }
        }

        let slot = self.link(key)?;
        let body = self.lowerer.lower(
            function,
            &self.guest,
            self.config.optimizations.dead_code,
            &self.links,
        )?;
        let code = module::assemble(self.lowerer.signatures(), &body);
        let compiled = self.runtime.instantiate(&code)?;

        self.runtime.install(slot, &compiled)?;

        Ok(CompiledBlock {
            slot,
            code,
            successors: self.lowerer.successors().to_vec(),
        })
    }

    fn release(&mut self) {
        for (_, slot) in self.links.drain() {
            self.runtime.release(slot);
        }
    }
}

pub struct Jit<'a, F: Frontend> {
    builder: BlockBuilder<F>,
    compiler: Compiler,
    lookup: HashMap<u64, CompiledBlock>,
    dependencies: HashMap<CodeDependency, Vec<u64>>,
    block_dependencies: HashMap<u64, Vec<CodeDependency>>,
    dispatch: Box<[DispatchEntry]>,
    status: Box<Cell<u32>>,
    _memory: DataMemory<'a>,
}

impl<'a, F: Frontend> Jit<'a, F> {
    pub fn new(frontend: F, config: Config, memory: DataMemory<'a>) -> Result<Self, JitError> {
        unsafe { Self::with_state_size(frontend, config, memory, size_of::<F::State>()) }
    }

    pub unsafe fn with_state_size(
        frontend: F,
        config: Config,
        memory: DataMemory<'a>,
        state_size: usize,
    ) -> Result<Self, JitError> {
        let guest = frontend.guest().clone();

        for slot in &guest.layout.slots {
            if slot.offset as usize + slot.size as usize > state_size {
                return Err(JitError::Layout(slot.name));
            }
        }

        let access = access(&config, &guest, &memory)?;
        let mut optimizations = config.optimizations;

        if matches!(
            config.access,
            MemoryAccess::Callbacks | MemoryAccess::Fastmem
        ) {
            optimizations.forward_stores = false;
        }

        let dispatch: Box<[DispatchEntry]> = (0..DISPATCH_SLOTS)
            .map(|_| DispatchEntry::empty())
            .collect();
        let status = Box::new(Cell::new(CONTINUE));
        let linkage = Linkage {
            status: ptr::from_ref(&*status) as usize as u32,
            dispatch: dispatch.as_ptr() as usize as u32,
            dispatch_shift: config.dispatch_shift,
            linking: config.linking,
        };

        Ok(Self {
            builder: BlockBuilder::new(frontend, config.max_block_instructions, optimizations),
            compiler: Compiler {
                guest,
                config,
                lowerer: Lowerer::new(access, linkage),
                runtime: Runtime::new()?,
                links: HashMap::new(),
            },
            lookup: HashMap::new(),
            dependencies: HashMap::new(),
            block_dependencies: HashMap::new(),
            dispatch,
            status,
            _memory: memory,
        })
    }

    pub fn frontend(&self) -> &F {
        self.builder.frontend()
    }

    fn dispatch_entry(&self, key: u64) -> &DispatchEntry {
        let index =
            ((key >> self.compiler.config.dispatch_shift) ^ (key >> KEY_MIX_SHIFT)) as usize;

        &self.dispatch[index % DISPATCH_SLOTS]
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
        let key = at.key();
        let dispatch = self.dispatch_entry(key);

        if dispatch.tag.get() != key {
            return Ok(Some(at));
        }

        let entry =
            unsafe { std::mem::transmute::<usize, BlockEntry>(dispatch.slot.get() as usize) };
        self.status.set(CONTINUE);

        let next = unsafe { entry(ptr::from_mut(state).cast(), key) };

        if self.status.get() == EXIT {
            return Ok(None);
        }

        let next = F::Location::from_key(next);
        self.builder.frontend().write_location(state, next);

        Ok(Some(next))
    }

    #[cold]
    #[inline(never)]
    fn miss(&mut self, code: &dyn GuestMem, key: u64) -> Result<Compilation, JitError> {
        let mut outcome = Compilation::default();

        let slot = if let Some(block) = self.lookup.get(&key) {
            block.slot
        } else {
            let block = self
                .builder
                .build(code, F::Location::from_key(key))
                .ok_or(JitError::Translate(key))?;
            let dependencies = block.dependencies;
            let compiled = self.compiler.compile(block.function, key)?;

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

            let slot = compiled.slot;
            self.lookup.insert(key, compiled);
            outcome.compiled = true;

            slot
        };

        let dispatch = self.dispatch_entry(key);
        dispatch.tag.set(key);
        dispatch.slot.set(slot);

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
        self.miss(code, at.key())
    }

    pub fn code(&self, at: F::Location) -> Option<&[u8]> {
        Some(&self.lookup.get(&at.key())?.code)
    }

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

    pub fn listing(&mut self, code: &dyn GuestMem, at: F::Location) -> Result<Listing, JitError> {
        self.precompile(code, at)?;

        let block = self
            .builder
            .build(code, at)
            .ok_or(JitError::Translate(at.key()))?;
        let gir = block
            .function
            .display(&self.compiler.guest.host_functions)
            .to_string();
        let code = self.code(at).unwrap_or_default().to_vec();

        Ok(Listing {
            gir,
            mir: String::new(),
            code,
        })
    }

    pub fn invalidate(&mut self, at: F::Location) -> Result<Invalidation<F::Location>, JitError> {
        let key = at.key();
        let mut outcome = Invalidation::default();

        if let Some(block) = self.lookup.remove(&key) {
            self.compiler.runtime.reset(block.slot)?;
            outcome.locations.push(at);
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
            dispatch.reset();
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
        let outcome = Invalidation {
            locations: self.locations().collect(),
            released_dependencies: self.dependencies.keys().copied().collect(),
        };

        self.compiler.release();

        for entry in &self.dispatch {
            entry.reset();
        }

        self.lookup.clear();
        self.dependencies.clear();
        self.block_dependencies.clear();

        Ok(outcome)
    }
}

impl<F: Frontend> Drop for Jit<'_, F> {
    fn drop(&mut self) {
        self.compiler.release();
    }
}

const _: () = assert!(size_of::<DispatchEntry>() == 1 << DISPATCH_ENTRY_SHIFT);
const _: () = assert!(std::mem::offset_of!(DispatchEntry, slot) == DISPATCH_SLOT_OFFSET as usize);
