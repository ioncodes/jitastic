#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryAccess {
    Callbacks,
    Direct,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryAccessCallbacks {
    pub user_context: *mut u8,
    pub read: unsafe extern "C" fn(*mut u8, u64, u32) -> u64,
    pub write: unsafe extern "C" fn(*mut u8, u64, u32, u64),
}

#[derive(Debug)]
pub enum DataMemory<'a> {
    None,
    Callbacks(&'a MemoryAccessCallbacks),
    Direct(&'a mut [u8]),
}
