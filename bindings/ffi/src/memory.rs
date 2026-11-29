use std::ffi::c_void;
use std::{ptr, slice};

use jitastic::jit_gir::{CodeDependency, GuestMem, MemoryRegion};
use jitastic::jit_rt::{
    DataMemory, Direct, Fastmem, MemoryAccess, MemoryAccessCallbacks, PageTable,
};

use crate::types::raw_slice;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawCallbacks {
    pub user_context: *mut u8,
    pub read: Option<unsafe extern "C" fn(*mut u8, u64, u32) -> u64>,
    pub write: Option<unsafe extern "C" fn(*mut u8, u64, u32, u64)>,
}

impl From<RawCallbacks> for MemoryAccessCallbacks {
    fn from(raw: RawCallbacks) -> Self {
        MemoryAccessCallbacks {
            user_context: raw.user_context,
            read: raw.read.expect("memory read callback is null"),
            write: raw.write.expect("memory write callback is null"),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawDataMemory {
    pub kind: MemoryAccess,
    pub page_shift: u32,
    pub base: *mut u8,
    pub size: usize,
    pub callbacks: RawCallbacks,
    pub page_table: *const usize,
}

impl RawDataMemory {
    const EMPTY: Self = Self {
        kind: MemoryAccess::Direct,
        page_shift: 0,
        base: ptr::null_mut(),
        size: 0,
        callbacks: RawCallbacks {
            user_context: ptr::null_mut(),
            read: None,
            write: None,
        },
        page_table: ptr::null(),
    };
}

pub unsafe fn data_memory(raw: *const RawDataMemory) -> DataMemory<'static> {
    let Some(raw) = (unsafe { raw.as_ref() }) else {
        return DataMemory::None;
    };

    match raw.kind {
        MemoryAccess::Callbacks => DataMemory::Callbacks(raw.callbacks.into()),
        MemoryAccess::Direct => {
            DataMemory::Direct(unsafe { Direct::from_raw_parts(raw.base, raw.size) })
        }
        MemoryAccess::Fastmem => {
            let page_table = (!raw.page_table.is_null()).then_some(PageTable {
                base: raw.page_table,
                shift: raw.page_shift,
            });

            DataMemory::Fastmem(Fastmem {
                direct: unsafe { Direct::from_raw_parts(raw.base, raw.size) },
                callbacks: raw.callbacks.into(),
                page_table,
            })
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_memory_callbacks(callbacks: RawCallbacks) -> RawDataMemory {
    RawDataMemory {
        kind: MemoryAccess::Callbacks,
        callbacks,
        ..RawDataMemory::EMPTY
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_memory_direct(base: *mut u8, size: usize) -> RawDataMemory {
    RawDataMemory {
        kind: MemoryAccess::Direct,
        base,
        size,
        ..RawDataMemory::EMPTY
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_memory_fastmem(
    base: *mut u8,
    size: usize,
    callbacks: RawCallbacks,
    page_table: *const usize,
    page_shift: u32,
) -> RawDataMemory {
    RawDataMemory {
        kind: MemoryAccess::Fastmem,
        page_shift,
        base,
        size,
        callbacks,
        page_table,
    }
}

pub struct Dependencies<'a>(&'a mut Vec<CodeDependency>);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawCodeSource {
    pub base: u64,
    pub bytes: *const u8,
    pub length: usize,
    pub user: *mut c_void,
    pub read: Option<unsafe extern "C" fn(*mut c_void, u64, *mut u8, usize) -> bool>,
    pub code_dependencies:
        Option<unsafe extern "C" fn(*mut c_void, u64, usize, *mut Dependencies<'static>)>,
}

impl GuestMem for RawCodeSource {
    fn read(&self, address: u64, buffer: &mut [u8]) -> bool {
        if let Some(read) = self.read {
            return unsafe { read(self.user, address, buffer.as_mut_ptr(), buffer.len()) };
        }

        MemoryRegion {
            base: self.base,
            bytes: unsafe { raw_slice(self.bytes, self.length) },
        }
        .read(address, buffer)
    }

    fn code_dependencies(&self, address: u64, length: usize, output: &mut Vec<CodeDependency>) {
        if let Some(code_dependencies) = self.code_dependencies {
            let mut dependencies = Dependencies(output);
            let dependencies = ptr::from_mut(&mut dependencies).cast();
            unsafe { code_dependencies(self.user, address, length, dependencies) };
        }
    }
}

pub struct Code<'a>(pub &'a dyn GuestMem);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_code_read(
    code: *const Code<'_>,
    address: u64,
    buffer: *mut u8,
    length: usize,
) -> bool {
    let code = unsafe { &*code };

    if length == 0 {
        return code.0.read(address, &mut []);
    }

    code.0.read(address, unsafe {
        slice::from_raw_parts_mut(buffer, length)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_dependencies_push(
    dependencies: *mut Dependencies<'_>,
    dependency: CodeDependency,
) {
    unsafe { &mut *dependencies }.0.push(dependency);
}
