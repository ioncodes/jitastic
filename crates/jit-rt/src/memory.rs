use std::marker::PhantomData;

/// How generated code reaches guest memory.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum MemoryAccess {
    /// Every access calls the read or write callback.
    Callbacks,
    /// Accesses go straight to a host buffer at its base plus the guest address.
    Direct,
    /// Like `Direct`, but accesses that fault are redirected to the callbacks and rewritten. The
    /// caller forwards faults to the engine's `handle_fault`.
    Fastmem,
}

/// Functions that perform guest memory accesses on behalf of generated code.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryAccessCallbacks {
    /// Passed unchanged as the first argument of both callbacks.
    pub user_context: *mut u8,
    /// Called with the user context, the guest address and the access size in bytes. Returns the
    /// loaded value in its low bits.
    pub read: unsafe extern "C" fn(*mut u8, u64, u32) -> u64,
    /// Called with the user context, the guest address, the access size in bytes and the value to
    /// store in its low bits.
    pub write: unsafe extern "C" fn(*mut u8, u64, u32, u64),
}

/// A host buffer that holds the guest address space.
#[derive(Debug)]
pub struct Direct<'a> {
    base: *mut u8,
    size: usize,
    _memory: PhantomData<&'a mut [u8]>,
}

impl<'a> Direct<'a> {
    pub fn new(memory: &'a mut [u8]) -> Self {
        Self {
            base: memory.as_mut_ptr(),
            size: memory.len(),
            _memory: PhantomData,
        }
    }

    /// Describes the buffer of `size` bytes at `base`.
    ///
    /// # Safety
    ///
    /// `base` must be valid for reads and writes of `size` bytes for `'a`.
    pub unsafe fn from_raw_parts(base: *mut u8, size: usize) -> Self {
        Self {
            base,
            size,
            _memory: PhantomData,
        }
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn contains(&self, address: *const u8) -> bool {
        let start = self.base as usize;
        let address = address as usize;

        address >= start && address - start < self.size
    }
}

/// A table that tells fastmem code which guest pages the buffer backs.
#[derive(Clone, Copy, Debug)]
pub struct PageTable {
    /// One entry per guest page, indexed by the guest address shifted right by `shift`.
    ///
    /// A nonzero entry means the page is accessed directly and zero means it goes to the callbacks.
    /// The table must cover the whole address space and stay valid while code using it exists.
    pub base: *const usize,
    /// The log2 of the page size in bytes.
    pub shift: u32,
}

/// Memory for [`MemoryAccess::Fastmem`].
#[derive(Debug)]
pub struct Fastmem<'a> {
    pub direct: Direct<'a>,
    /// Called for accesses that fault.
    pub callbacks: MemoryAccessCallbacks,
    /// Lets a rewritten access keep going direct for mapped pages instead of always calling the
    /// callbacks. Only the JIT engine uses it.
    pub page_table: Option<PageTable>,
}

/// The guest memory generated code runs on. The variant must match the configured [`MemoryAccess`].
#[derive(Debug)]
pub enum DataMemory<'a> {
    None,
    Callbacks(MemoryAccessCallbacks),
    Direct(Direct<'a>),
    Fastmem(Fastmem<'a>),
}
