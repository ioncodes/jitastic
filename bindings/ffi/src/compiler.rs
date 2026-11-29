use std::ffi::c_void;

use jitastic::jit_gir::FunctionBuilder;

use crate::error::{Status, status};
use crate::guest::CGuest;
use crate::memory::{RawDataMemory, data_memory};
use crate::types::OpaqueState;
use jitastic::{Block, Compiler, Config, FaultResult};

pub struct CCompiler(Compiler<OpaqueState>);

pub struct CBlock(Block<OpaqueState>);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_compiler_new(
    guest: *const CGuest,
    config: *const Config,
    state_size: usize,
    out: *mut *mut CCompiler,
) -> Status {
    let guest = unsafe { &*guest }.build();
    let config = unsafe { config.as_ref() }.copied().unwrap_or_default();
    let compiler = unsafe { Compiler::with_state_size(&guest, config, state_size) };

    status(compiler.map(|compiler| unsafe {
        out.write(Box::into_raw(Box::new(CCompiler(compiler))));
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_compiler_free(compiler: *mut CCompiler) {
    if !compiler.is_null() {
        drop(unsafe { Box::from_raw(compiler) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_compile(
    compiler: *mut CCompiler,
    builder: *const FunctionBuilder,
    memory: *const RawDataMemory,
    out: *mut *mut CBlock,
) -> Status {
    let compiler = unsafe { &mut *compiler };
    let function = unsafe { &*builder }.function();
    let memory = unsafe { data_memory(memory) };
    let block = compiler.0.compile(function, &memory);

    status(block.map(|block| unsafe {
        out.write(Box::into_raw(Box::new(CBlock(block))));
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_block_free(block: *mut CBlock) {
    if !block.is_null() {
        drop(unsafe { Box::from_raw(block) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_block_run(
    block: *const CBlock,
    state: *mut c_void,
    memory: *const RawDataMemory,
) {
    let block = unsafe { &*block };
    let state = unsafe { &mut *state.cast::<OpaqueState>() };

    block.0.run(state, unsafe { data_memory(memory) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_block_code(block: *const CBlock, length: *mut usize) -> *const u8 {
    let code = unsafe { &*block }.0.code();
    unsafe { length.write(code.len()) };

    code.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_block_handle_fault(
    block: *const CBlock,
    instruction_address: *const u8,
    fault_address: *const u8,
    out: *mut FaultResult,
) -> Status {
    let block = unsafe { &*block };
    let result = block.0.handle_fault(instruction_address, fault_address);

    status(result.map(|result| unsafe { out.write(result) }))
}
