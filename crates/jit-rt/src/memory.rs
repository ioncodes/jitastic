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

#[derive(Clone, Copy, Debug)]
pub struct Direct {
    pub base: *mut u8,
    pub size: usize,
}

impl Direct {
    pub fn contains(&self, address: *const u8) -> bool {
        let start = self.base as usize;
        let address = address as usize;

        address >= start && address - start < self.size
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Fastmem {
    pub direct: Direct,
    pub callbacks: MemoryAccessCallbacks,
}

#[derive(Debug)]
pub enum DataMemory<'a> {
    None,
    Callbacks(&'a MemoryAccessCallbacks),
    Direct(Direct),
    Fastmem(Fastmem),
}
