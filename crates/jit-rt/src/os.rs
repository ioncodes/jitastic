#[cfg(windows)]
mod windows {
    use std::io;
    use std::ptr::NonNull;

    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub fn page_size() -> usize {
        unsafe {
            let mut info: SYSTEM_INFO = std::mem::zeroed();
            GetSystemInfo(&mut info);

            info.dwPageSize as usize
        }
    }

    pub unsafe fn map(size: usize) -> io::Result<NonNull<u8>> {
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };

        NonNull::new(base.cast()).ok_or_else(io::Error::last_os_error)
    }

    pub unsafe fn protect(address: *mut u8, size: usize, executable: bool) -> io::Result<()> {
        let protection = if executable {
            PAGE_EXECUTE_READ
        } else {
            PAGE_READWRITE
        };

        let mut previous = 0;
        if unsafe { VirtualProtect(address.cast(), size, protection, &mut previous) } == 0 {
            return Err(io::Error::last_os_error());
        }

        if executable
            && unsafe { FlushInstructionCache(GetCurrentProcess(), address.cast(), size) } == 0
        {
            return Err(io::Error::last_os_error());
        }

        Ok(())
    }

    pub unsafe fn unmap(address: NonNull<u8>, _size: usize) {
        unsafe { VirtualFree(address.as_ptr().cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
mod apple {
    use std::ffi::c_void;
    use std::io;
    use std::ptr::NonNull;

    unsafe extern "C" {
        fn sys_icache_invalidate(start: *mut c_void, size: usize);
    }

    pub fn page_size() -> usize {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    pub unsafe fn map(size: usize) -> io::Result<NonNull<u8>> {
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

        NonNull::new(base.cast()).ok_or_else(io::Error::last_os_error)
    }

    pub unsafe fn protect(address: *mut u8, size: usize, executable: bool) -> io::Result<()> {
        unsafe { libc::pthread_jit_write_protect_np(libc::c_int::from(executable)) };

        if executable {
            unsafe { sys_icache_invalidate(address.cast(), size) };
        }

        Ok(())
    }

    pub unsafe fn unmap(address: NonNull<u8>, size: usize) {
        unsafe { libc::munmap(address.as_ptr().cast(), size) };
    }
}

#[cfg(all(unix, not(all(target_vendor = "apple", target_arch = "aarch64"))))]
mod unix {
    use std::io;
    use std::ptr::NonNull;

    pub fn page_size() -> usize {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    pub unsafe fn map(size: usize) -> io::Result<NonNull<u8>> {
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

        NonNull::new(base.cast()).ok_or_else(io::Error::last_os_error)
    }

    pub unsafe fn protect(address: *mut u8, size: usize, executable: bool) -> io::Result<()> {
        let protection = if executable {
            libc::PROT_READ | libc::PROT_EXEC
        } else {
            libc::PROT_READ | libc::PROT_WRITE
        };

        if unsafe { libc::mprotect(address.cast(), size, protection) } != 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(())
    }

    pub unsafe fn unmap(address: NonNull<u8>, size: usize) {
        unsafe { libc::munmap(address.as_ptr().cast(), size) };
    }
}

#[cfg(windows)]
pub use windows::*;

#[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
pub use apple::*;

#[cfg(all(unix, not(all(target_vendor = "apple", target_arch = "aarch64"))))]
pub use unix::*;
