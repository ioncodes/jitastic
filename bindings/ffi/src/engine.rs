use std::ffi::{c_char, c_void};
use std::ptr;

use jitastic::jit_gir::CodeDependency;

use crate::error::{Status, status};
use crate::frontend::{CFrontend, RawFrontend};
use crate::guest::CGuest;
use crate::memory::{RawCodeSource, RawDataMemory, data_memory};
use crate::types::{OpaqueState, c_string};
use jitastic::{Config, FaultResult, FaultStatistics, Jit};

pub struct CEngine(Jit<'static, CFrontend>);

#[repr(C)]
#[derive(Debug)]
pub struct RawListing {
    pub gir: *mut c_char,
    pub mir: *mut c_char,
    pub code: *mut u8,
    pub code_length: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_new(
    guest: *const CGuest,
    frontend: *const RawFrontend,
    config: *const Config,
    memory: *const RawDataMemory,
    state_size: usize,
    out: *mut *mut CEngine,
) -> Status {
    let frontend = CFrontend {
        guest: unsafe { &*guest }.build(),
        raw: unsafe { *frontend },
    };
    let config = unsafe { config.as_ref() }.copied().unwrap_or_default();
    let memory = unsafe { data_memory(memory) };
    let jit = unsafe { Jit::with_state_size(frontend, config, memory, state_size) };

    status(jit.map(|jit| unsafe {
        out.write(Box::into_raw(Box::new(CEngine(jit))));
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_free(engine: *mut CEngine) {
    if !engine.is_null() {
        drop(unsafe { Box::from_raw(engine) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_run(
    engine: *mut CEngine,
    code: *const RawCodeSource,
    at: u64,
    state: *mut c_void,
) -> Status {
    let engine = unsafe { &mut *engine };
    let state = unsafe { &mut *state.cast::<OpaqueState>() };

    status(engine.0.run(unsafe { &*code }, at, state))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_run_cached(
    engine: *mut CEngine,
    at: u64,
    state: *mut c_void,
    exited: *mut bool,
    next: *mut u64,
) -> Status {
    let engine = unsafe { &mut *engine };
    let state = unsafe { &mut *state.cast::<OpaqueState>() };
    let location = engine.0.run_cached(at, state);

    status(location.map(|location| unsafe {
        exited.write(location.is_none());
        next.write(location.unwrap_or(at));
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_precompile(
    engine: *mut CEngine,
    code: *const RawCodeSource,
    at: u64,
    compiled: *mut bool,
) -> Status {
    let engine = unsafe { &mut *engine };
    let compilation = engine.0.precompile(unsafe { &*code }, at);

    status(compilation.map(|compilation| {
        if !compiled.is_null() {
            unsafe { compiled.write(compilation.compiled) };
        }
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_block_count(engine: *const CEngine) -> usize {
    unsafe { &*engine }.0.block_count()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_code(
    engine: *const CEngine,
    at: u64,
    length: *mut usize,
) -> *const u8 {
    let Some(code) = unsafe { &*engine }.0.code(at) else {
        return ptr::null();
    };

    unsafe { length.write(code.len()) };

    code.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_invalidate(
    engine: *mut CEngine,
    at: u64,
    removed: *mut usize,
) -> Status {
    let invalidation = unsafe { &mut *engine }.0.invalidate(at);

    status(invalidation.map(|invalidation| {
        if !removed.is_null() {
            unsafe { removed.write(invalidation.locations.len()) };
        }
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_invalidate_dependency(
    engine: *mut CEngine,
    dependency: CodeDependency,
    removed: *mut usize,
) -> Status {
    let engine = unsafe { &mut *engine };
    let invalidation = engine.0.invalidate_dependency(dependency);

    status(invalidation.map(|invalidation| {
        if !removed.is_null() {
            unsafe { removed.write(invalidation.locations.len()) };
        }
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_clear(engine: *mut CEngine) -> Status {
    status(unsafe { &mut *engine }.0.clear())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_handle_fault(
    engine: *const CEngine,
    instruction_address: *const u8,
    fault_address: *const u8,
    out: *mut FaultResult,
) -> Status {
    let engine = unsafe { &*engine };
    let result = engine.0.handle_fault(instruction_address, fault_address);

    status(result.map(|result| unsafe { out.write(result) }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_fault_statistics(engine: *const CEngine) -> FaultStatistics {
    unsafe { &*engine }.0.fault_statistics()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_engine_listing(
    engine: *mut CEngine,
    code: *const RawCodeSource,
    at: u64,
    out: *mut RawListing,
) -> Status {
    let engine = unsafe { &mut *engine };
    let listing = engine.0.listing(unsafe { &*code }, at);

    status(listing.map(|listing| {
        let code = Box::into_raw(listing.code.into_boxed_slice());

        let listing = RawListing {
            gir: c_string(listing.gir).into_raw(),
            mir: c_string(listing.mir).into_raw(),
            code: code.cast(),
            code_length: code.len(),
        };

        unsafe { out.write(listing) };
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_listing_free(listing: *mut RawListing) {
    let listing = unsafe { &mut *listing };

    unsafe {
        crate::error::jit_string_free(listing.gir);
        crate::error::jit_string_free(listing.mir);
    }

    if !listing.code.is_null() {
        let code = ptr::slice_from_raw_parts_mut(listing.code, listing.code_length);
        drop(unsafe { Box::from_raw(code) });
    }

    *listing = RawListing {
        gir: ptr::null_mut(),
        mir: ptr::null_mut(),
        code: ptr::null_mut(),
        code_length: 0,
    };
}
