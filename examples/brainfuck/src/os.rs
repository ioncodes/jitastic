use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

use jitastic::{FaultError, FaultResult, Jit};

use crate::frontend::BrainfuckFrontend;

#[cfg(windows)]
mod windows {
    use std::ptr;

    use jitastic::FaultResult;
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

#[cfg(unix)]
mod unix {
    use std::ptr;

    use jitastic::FaultResult;

    // macOS may report an access to a protected page as SIGBUS instead of SIGSEGV.
    #[cfg(target_os = "linux")]
    const SIGNALS: &[libc::c_int] = &[libc::SIGSEGV];

    #[cfg(target_os = "macos")]
    const SIGNALS: &[libc::c_int] = &[libc::SIGSEGV, libc::SIGBUS];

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

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn instruction_address(context: &libc::ucontext_t) -> *const u8 {
        context.uc_mcontext.gregs[libc::REG_RIP as usize] as *const u8
    }

    /// Pushes the return address onto the guest stack and resumes at the target.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    unsafe fn redirect(
        context: &mut libc::ucontext_t,
        target: *const u8,
        return_address: *const u8,
    ) {
        let registers = &mut context.uc_mcontext.gregs;
        registers[libc::REG_RSP as usize] -= 8;
        let stack = registers[libc::REG_RSP as usize] as *mut u64;
        unsafe { stack.write(return_address as u64) };
        registers[libc::REG_RIP as usize] = target as i64;
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    fn instruction_address(context: &libc::ucontext_t) -> *const u8 {
        context.uc_mcontext.pc as *const u8
    }

    /// Loads the return address into the link register and resumes at the target.
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    unsafe fn redirect(
        context: &mut libc::ucontext_t,
        target: *const u8,
        return_address: *const u8,
    ) {
        context.uc_mcontext.regs[30] = return_address as u64;
        context.uc_mcontext.pc = target as u64;
    }

    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    fn instruction_address(context: &libc::ucontext_t) -> *const u8 {
        unsafe { (*context.uc_mcontext).__ss.__rip as *const u8 }
    }

    /// Pushes the return address onto the guest stack and resumes at the target.
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    unsafe fn redirect(
        context: &mut libc::ucontext_t,
        target: *const u8,
        return_address: *const u8,
    ) {
        let state = unsafe { &mut (*context.uc_mcontext).__ss };
        state.__rsp -= 8;
        unsafe { (state.__rsp as *mut u64).write(return_address as u64) };
        state.__rip = target as u64;
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn instruction_address(context: &libc::ucontext_t) -> *const u8 {
        unsafe { (*context.uc_mcontext).__ss.__pc as *const u8 }
    }

    /// Loads the return address into the link register and resumes at the target.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    unsafe fn redirect(
        context: &mut libc::ucontext_t,
        target: *const u8,
        return_address: *const u8,
    ) {
        let state = unsafe { &mut (*context.uc_mcontext).__ss };
        state.__lr = return_address as u64;
        state.__pc = target as u64;
    }

    unsafe extern "C" fn handle_signal(
        _signal: libc::c_int,
        info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) {
        let context = unsafe { &mut *context.cast::<libc::ucontext_t>() };
        let instruction_address = instruction_address(context);
        let fault_address = unsafe { (*info).si_addr() }.cast::<u8>().cast_const();

        match super::handle_fault(instruction_address, fault_address)
            .unwrap_or_else(|_| std::process::abort())
        {
            FaultResult::Handled => {}
            FaultResult::Redirect {
                target,
                return_address,
            } => unsafe { redirect(context, target, return_address) },
            FaultResult::NotOurs => std::process::abort(),
        }
    }

    pub fn install() {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_flags = libc::SA_SIGINFO;
        action.sa_sigaction = handle_signal as *const () as usize;
        unsafe { libc::sigemptyset(&mut action.sa_mask) };

        for &signal in SIGNALS {
            unsafe { libc::sigaction(signal, &action, ptr::null_mut()) };
        }
    }
}

#[cfg(windows)]
pub use windows::{map, unmap};

#[cfg(unix)]
pub use unix::{map, unmap};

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

    #[cfg(unix)]
    unix::install();
}
