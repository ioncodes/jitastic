use std::ptr::NonNull;

#[derive(Clone, Copy)]
pub struct Mapping {
    pub writable: NonNull<u8>,
    pub executable: NonNull<u8>,
}

#[cfg(windows)]
mod windows {
    use std::io;
    use std::ptr::NonNull;

    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_EXECUTE, FILE_MAP_READ, FILE_MAP_WRITE,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_EXECUTE_READWRITE, UnmapViewOfFile,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::Mapping;

    pub fn page_size() -> usize {
        unsafe {
            let mut info: SYSTEM_INFO = std::mem::zeroed();
            GetSystemInfo(&mut info);

            info.dwPageSize as usize
        }
    }

    pub unsafe fn map(size: usize) -> io::Result<Mapping> {
        let length = size as u64;

        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_EXECUTE_READWRITE,
                (length >> 32) as u32,
                length as u32,
                std::ptr::null(),
            )
        };

        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }

        let writable = unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, size) };

        let Some(writable) = NonNull::<u8>::new(writable.Value.cast()) else {
            let error = io::Error::last_os_error();
            unsafe { CloseHandle(handle) };

            return Err(error);
        };

        let executable =
            unsafe { MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, size) };

        let Some(executable) = NonNull::<u8>::new(executable.Value.cast()) else {
            let error = io::Error::last_os_error();

            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: writable.as_ptr().cast(),
                });
                CloseHandle(handle);
            }

            return Err(error);
        };

        unsafe { CloseHandle(handle) };

        Ok(Mapping {
            writable,
            executable,
        })
    }

    pub const PROTECTS_PAGES: bool = false;

    pub unsafe fn begin_writes() {}

    pub unsafe fn end_writes() {}

    pub unsafe fn unprotect(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    pub unsafe fn protect(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    pub unsafe fn flush(address: *mut u8, size: usize) -> io::Result<()> {
        if unsafe { FlushInstructionCache(GetCurrentProcess(), address.cast(), size) } == 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(())
    }

    pub unsafe fn unmap(mapping: Mapping, _size: usize) {
        for view in [mapping.writable, mapping.executable] {
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view.as_ptr().cast(),
                })
            };
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux {
    use std::io;
    use std::ptr::NonNull;

    use super::Mapping;

    pub fn page_size() -> usize {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    pub unsafe fn map(size: usize) -> io::Result<Mapping> {
        let fd = unsafe { libc::memfd_create(c"jit-rt".as_ptr(), libc::MFD_CLOEXEC) };

        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        if unsafe { libc::ftruncate(fd, size as libc::off_t) } != 0 {
            let error = io::Error::last_os_error();
            unsafe { libc::close(fd) };

            return Err(error);
        }

        let writable = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if writable == libc::MAP_FAILED {
            let error = io::Error::last_os_error();
            unsafe { libc::close(fd) };

            return Err(error);
        }

        let executable = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if executable == libc::MAP_FAILED {
            let error = io::Error::last_os_error();

            unsafe {
                libc::munmap(writable, size);
                libc::close(fd);
            }

            return Err(error);
        }

        unsafe { libc::close(fd) };

        Ok(Mapping {
            writable: NonNull::new(writable.cast()).expect("mmap returned a null mapping"),
            executable: NonNull::new(executable.cast()).expect("mmap returned a null mapping"),
        })
    }

    pub const PROTECTS_PAGES: bool = false;

    pub unsafe fn begin_writes() {}

    pub unsafe fn end_writes() {}

    pub unsafe fn unprotect(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    pub unsafe fn protect(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub unsafe fn flush(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    /// Makes code written through the writable view visible to instruction fetch from the
    /// executable view.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn flush(address: *mut u8, size: usize) -> io::Result<()> {
        use std::arch::asm;

        let start = address as usize;
        let end = start + size;
        let ctr: usize;

        unsafe { asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack)) };

        // The IDC bit means data cache cleaning is not required for coherence.
        if ctr & (1 << 28) == 0 {
            let line = 4 << ((ctr >> 16) & 15);
            for line_address in (start & !(line - 1)..end).step_by(line) {
                unsafe { asm!("dc cvau, {}", in(reg) line_address, options(nostack)) };
            }
        }

        unsafe { asm!("dsb ish", options(nostack)) };

        // The DIC bit means instruction cache invalidation is not required for coherence.
        if ctr & (1 << 29) == 0 {
            let line = 4 << (ctr & 15);
            for line_address in (start & !(line - 1)..end).step_by(line) {
                unsafe { asm!("ic ivau, {}", in(reg) line_address, options(nostack)) };
            }
            unsafe { asm!("dsb ish", options(nostack)) };
        }

        unsafe { asm!("isb", options(nostack)) };

        Ok(())
    }

    pub unsafe fn unmap(mapping: Mapping, size: usize) {
        for view in [mapping.writable, mapping.executable] {
            unsafe { libc::munmap(view.as_ptr().cast(), size) };
        }
    }
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
mod apple {
    use std::ffi::c_void;
    use std::io;
    use std::ptr::NonNull;

    use super::Mapping;

    unsafe extern "C" {
        fn sys_icache_invalidate(start: *mut c_void, size: usize);
    }

    pub fn page_size() -> usize {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    pub unsafe fn map(size: usize) -> io::Result<Mapping> {
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };

        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        let base = NonNull::new(base.cast()).ok_or_else(io::Error::last_os_error)?;

        Ok(Mapping {
            writable: base,
            executable: base,
        })
    }

    pub const PROTECTS_PAGES: bool = false;

    /// Makes `MAP_JIT` memory writable and not executable for this thread.
    pub unsafe fn begin_writes() {
        unsafe { libc::pthread_jit_write_protect_np(0) };
    }

    /// Makes `MAP_JIT` memory executable and not writable for this thread.
    pub unsafe fn end_writes() {
        unsafe { libc::pthread_jit_write_protect_np(1) };
    }

    pub unsafe fn unprotect(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    pub unsafe fn protect(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    pub unsafe fn flush(address: *mut u8, size: usize) -> io::Result<()> {
        unsafe { sys_icache_invalidate(address.cast(), size) };

        Ok(())
    }

    pub unsafe fn unmap(mapping: Mapping, size: usize) {
        unsafe { libc::munmap(mapping.writable.as_ptr().cast(), size) };
    }
}

#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        all(target_vendor = "apple", target_arch = "aarch64")
    ))
))]
mod unix {
    use std::io;
    use std::ptr::NonNull;

    use super::Mapping;

    pub fn page_size() -> usize {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    pub unsafe fn map(size: usize) -> io::Result<Mapping> {
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };

        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        let base = NonNull::new(base.cast()).ok_or_else(io::Error::last_os_error)?;

        Ok(Mapping {
            writable: base,
            executable: base,
        })
    }

    pub const PROTECTS_PAGES: bool = true;

    pub unsafe fn begin_writes() {}

    pub unsafe fn end_writes() {}

    pub unsafe fn unprotect(address: *mut u8, size: usize) -> io::Result<()> {
        let protection = libc::PROT_READ | libc::PROT_WRITE;

        if unsafe { libc::mprotect(address.cast(), size, protection) } != 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(())
    }

    pub unsafe fn protect(address: *mut u8, size: usize) -> io::Result<()> {
        let protection = libc::PROT_READ | libc::PROT_EXEC;

        if unsafe { libc::mprotect(address.cast(), size, protection) } != 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(())
    }

    pub unsafe fn flush(_address: *mut u8, _size: usize) -> io::Result<()> {
        Ok(())
    }

    pub unsafe fn unmap(mapping: Mapping, size: usize) {
        unsafe { libc::munmap(mapping.writable.as_ptr().cast(), size) };
    }
}

#[cfg(windows)]
pub use windows::*;

#[cfg(any(target_os = "linux", target_os = "android"))]
pub use linux::*;

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
pub use apple::*;

#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        all(target_vendor = "apple", target_arch = "aarch64")
    ))
))]
pub use unix::*;
