pub struct MemoryModel {
    access_size: i8,
    endianness: Endianness,
    access: MemoryAccess,
}

enum Endianness {
    BigEndian,
    LittleEndian,
}

pub enum MemoryAccess {
    Callbacks(MemoryAccessCallbacks),
    // Direct(MemoryAccessDirect),
    // Fastmem(MemoryAccessFastmem),
}

#[repr(C)]
pub struct MemoryAccessCallbacks {
    // Passed in as the first parameter to read and write.
    pub user_context: *mut u8,

    // Takes in the user_context, an address, and access size.
    // The result of read is assumed to be in native host-endianness.
    pub read: unsafe extern "C" fn(*mut u8, u64, u32) -> u64,
    pub write: unsafe extern "C" fn(*mut u8, u64, u32, u64),
}

pub struct MemoryAccessDirect {
    // The address of the direct pool, where the JIT will yolo accesses to
    pub memory_address: *mut u8,
}

pub struct MemoryAccessFastmem {
    // When a direct memory access faults, patch the JIT code to run the callback instead.
    memory_access_direct: MemoryAccessDirect,
    memory_access_callbacks: MemoryAccessCallbacks,
}
