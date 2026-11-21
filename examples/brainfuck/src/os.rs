use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

use crate::backend::{FaultError, FaultResult, Jit};

use crate::frontend::BrainfuckFrontend;

#[cfg(windows)]
mod windows {
    use std::ptr;

    use crate::backend::FaultResult;
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };

    pub fn map(size: usize, accessible: usize) -> *mut u8 {
        let base = unsafe { VirtualAlloc(ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base.is_null(), "cannot reserve the tape");

        let committed = unsafe { VirtualAlloc(base, accessible, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!committed.is_null(), "cannot commit the tape");

        base.cast()
    }

    pub unsafe fn unmap(base: *mut u8, _size: usize) {
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    unsafe extern "system" fn handle_exception(pointers: *mut EXCEPTION_POINTERS) -> i32 {
        let record = unsafe { &*(*pointers).ExceptionRecord };

        if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION {
            return EXCEPTION_CONTINUE_SEARCH;
        }

        let instruction_address = record.ExceptionAddress.cast::<u8>().cast_const();
        let fault_address = record.ExceptionInformation[1] as *const u8;

        match super::handle_fault(instruction_address, fault_address)
            .unwrap_or_else(|_| std::process::abort())
        {
            FaultResult::Handled => EXCEPTION_CONTINUE_EXECUTION,
            FaultResult::Redirect {
                target,
                return_address,
            } => {
                let context = unsafe { &mut *(*pointers).ContextRecord };
                context.Rsp -= 8;
                unsafe { (context.Rsp as *mut u64).write(return_address as u64) };
                context.Rip = target as u64;

                EXCEPTION_CONTINUE_EXECUTION
            }
            FaultResult::NotOurs => EXCEPTION_CONTINUE_SEARCH,
        }
    }

    pub fn install() {
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(handle_exception)) };
        assert!(!handler.is_null(), "cannot install the fault handler");
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::ptr;

    use crate::backend::FaultResult;

    pub fn map(size: usize, accessible: usize) -> *mut u8 {
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(base != libc::MAP_FAILED, "cannot map the tape");

        unsafe { libc::mprotect(base, accessible, libc::PROT_READ | libc::PROT_WRITE) };

        base.cast()
    }

    pub unsafe fn unmap(base: *mut u8, size: usize) {
        unsafe { libc::munmap(base.cast(), size) };
    }

    unsafe extern "C" fn handle_sigsegv(
        _signal: libc::c_int,
        info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) {
        let context = unsafe { &mut *context.cast::<libc::ucontext_t>() };
        let instruction_address = context.uc_mcontext.gregs[libc::REG_RIP as usize] as *const u8;
        let fault_address = unsafe { (*info).si_addr() }.cast::<u8>().cast_const();

        match super::handle_fault(instruction_address, fault_address)
            .unwrap_or_else(|_| std::process::abort())
        {
            FaultResult::Handled => {}
            FaultResult::Redirect {
                target,
                return_address,
            } => {
                let stack = &mut context.uc_mcontext.gregs[libc::REG_RSP as usize];
                *stack -= 8;
                unsafe { (*stack as *mut u64).write(return_address as u64) };
                context.uc_mcontext.gregs[libc::REG_RIP as usize] = target as i64;
            }
            FaultResult::NotOurs => std::process::abort(),
        }
    }

    pub fn install() {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_flags = libc::SA_SIGINFO;
        action.sa_sigaction = handle_sigsegv as *const () as usize;
        unsafe { libc::sigemptyset(&mut action.sa_mask) };

        unsafe { libc::sigaction(libc::SIGSEGV, &action, ptr::null_mut()) };
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::ptr;

    use crate::backend::FaultResult;

    pub fn map(size: usize, accessible: usize) -> *mut u8 {
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };

        assert!(base != libc::MAP_FAILED, "cannot map the tape");

        unsafe { libc::mprotect(base, accessible, libc::PROT_READ | libc::PROT_WRITE) };

        base.cast()
    }

    pub unsafe fn unmap(base: *mut u8, size: usize) {
        unsafe { libc::munmap(base.cast(), size) };
    }

    #[cfg(target_arch = "aarch64")]
    #[repr(C)]
    struct Machine {
        fault_address: u64,
        syndrome: u32,
        exception: u32,
        gpr: [u64; 32],
        pc: u64,
        cpsr: u32,
        flags: u32,
    }

    #[cfg(target_arch = "aarch64")]
    #[repr(C)]
    struct Context {
        onstack: i32,
        mask: libc::sigset_t,
        stack: libc::stack_t,
        link: *mut c_void,
        size: usize,
        machine: *mut Machine,
    }

    #[cfg(target_arch = "aarch64")]
    unsafe extern "C" fn handle_fault(
        _signal: libc::c_int,
        info: *mut libc::siginfo_t,
        context: *mut c_void,
    ) {
        let machine = unsafe { &mut *(*context.cast::<Context>()).machine };
        let instruction_address = machine.pc as *const u8;
        let fault_address = unsafe { (*info).si_addr() }.cast::<u8>().cast_const();

        match super::handle_fault(instruction_address, fault_address)
            .unwrap_or_else(|_| std::process::abort())
        {
            FaultResult::Handled => {}
            FaultResult::Redirect {
                target,
                return_address,
            } => {
                machine.gpr[30] = return_address as u64;
                machine.pc = target as u64;
            }
            FaultResult::NotOurs => std::process::abort(),
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub fn install() {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_flags = libc::SA_SIGINFO;
        action.sa_sigaction = handle_fault as *const () as usize;
        unsafe { libc::sigemptyset(&mut action.sa_mask) };

        for signal in [libc::SIGSEGV, libc::SIGBUS] {
            unsafe { libc::sigaction(signal, &action, ptr::null_mut()) };
        }
    }
}

#[cfg(windows)]
pub use windows::{map, unmap};

#[cfg(target_os = "linux")]
pub use linux::{map, unmap};

#[cfg(target_os = "macos")]
pub use macos::{map, unmap};

static ACTIVE: AtomicPtr<Jit<'static, BrainfuckFrontend>> = AtomicPtr::new(ptr::null_mut());

fn handle_fault(
    instruction_address: *const u8,
    fault_address: *const u8,
) -> Result<FaultResult, FaultError> {
    match unsafe { ACTIVE.load(Ordering::Acquire).as_ref() } {
        Some(jit) => jit.handle_fault(instruction_address, fault_address),
        None => Ok(FaultResult::NotOurs),
    }
}

pub fn install_fault_handler(jit: &Jit<'_, BrainfuckFrontend>) {
    ACTIVE.store(ptr::from_ref(jit).cast_mut().cast(), Ordering::Release);

    #[cfg(windows)]
    windows::install();

    #[cfg(target_os = "linux")]
    linux::install();

    #[cfg(target_os = "macos")]
    macos::install();
}
