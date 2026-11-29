use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::fmt::Display;

use crate::types::c_string;
use jitastic::{FaultError, JitError};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    Arena,
    Patch,
    CacheUnavailable,
    Layout,
    AddressSpace,
    Pin,
    Memory,
    Translate,
    Lower,
    Allocate,
    Assemble,
    Fault,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

fn fail(status: Status, message: impl Display) -> Status {
    LAST_ERROR.set(c_string(message));
    status
}

impl From<JitError> for Status {
    fn from(error: JitError) -> Self {
        let status = match error {
            JitError::Arena(_) => Status::Arena,
            JitError::Patch(_) => Status::Patch,
            JitError::CacheUnavailable => Status::CacheUnavailable,
            JitError::Layout(_) => Status::Layout,
            JitError::AddressSpace => Status::AddressSpace,
            JitError::Pin(_) => Status::Pin,
            JitError::Memory(_) => Status::Memory,
            JitError::Translate(_) => Status::Translate,
            JitError::Lower(_) => Status::Lower,
            JitError::Allocate(_) => Status::Allocate,
            JitError::Assemble(_) => Status::Assemble,
        };

        fail(status, error)
    }
}

impl From<FaultError> for Status {
    fn from(error: FaultError) -> Self {
        fail(Status::Fault, format_args!("{error:?}"))
    }
}

pub fn status<T, E: Into<Status>>(result: Result<T, E>) -> Status {
    match result {
        Ok(_) => Status::Ok,
        Err(error) => error.into(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|message| message.as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_string_free(text: *mut c_char) {
    if !text.is_null() {
        drop(unsafe { CString::from_raw(text) });
    }
}
