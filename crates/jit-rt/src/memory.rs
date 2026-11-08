use std::marker::PhantomData;

#[derive(Clone, Copy, Debug)]
pub enum MemoryAccess {
    Callbacks,
    Direct,
    Fastmem,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryAccessCallbacks {
    pub user_context: *mut u8,
    pub read: unsafe extern "C" fn(*mut u8, u64, u32) -> u64,
    pub write: unsafe extern "C" fn(*mut u8, u64, u32, u64),
}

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

#[derive(Clone, Copy, Debug)]
pub struct PageTable {
    pub base: *const usize,
    pub shift: u32,
}

#[derive(Debug)]
pub struct Fastmem<'a> {
    pub direct: Direct<'a>,
    pub callbacks: MemoryAccessCallbacks,
    pub page_table: Option<PageTable>,
}

#[derive(Debug)]
pub enum DataMemory<'a> {
    None,
    Callbacks(&'a MemoryAccessCallbacks),
    Direct(Direct<'a>),
    Fastmem(Fastmem<'a>),
}
