use std::ffi::c_void;
use std::ptr;

use jitastic::jit_gir::{Frontend, FunctionBuilder, Guest, GuestMem};

use crate::memory::Code;
use crate::types::OpaqueState;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RawInstruction {
    pub words: [u64; 4],
}

pub type Decode =
    unsafe extern "C" fn(*mut c_void, *const Code<'static>, u64, *mut RawInstruction) -> bool;
pub type Next = unsafe extern "C" fn(*mut c_void, u64, *const RawInstruction, *mut u64) -> bool;
pub type EndsBlock = unsafe extern "C" fn(*mut c_void, *const RawInstruction) -> bool;
pub type Translate =
    unsafe extern "C" fn(*mut c_void, *mut FunctionBuilder, *const RawInstruction, u64);
pub type FinishBlock = unsafe extern "C" fn(*mut c_void, *mut FunctionBuilder, u64);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawFrontend {
    pub user: *mut c_void,
    pub decode: Decode,
    pub next: Next,
    pub ends_block: EndsBlock,
    pub translate: Translate,
    pub finish_block: FinishBlock,
    pub begin_block: Option<unsafe extern "C" fn(*mut c_void, *mut FunctionBuilder, u64)>,
    pub write_location: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, u64)>,
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}

pub struct CFrontend {
    pub(crate) guest: Guest,
    pub(crate) raw: RawFrontend,
}

impl Drop for CFrontend {
    fn drop(&mut self) {
        if let Some(destroy) = self.raw.destroy {
            unsafe { destroy(self.raw.user) };
        }
    }
}

impl Frontend for CFrontend {
    type State = OpaqueState;
    type Location = u64;
    type Decoded = RawInstruction;

    fn guest(&self) -> &Guest {
        &self.guest
    }

    fn decode(&self, memory: &dyn GuestMem, at: u64) -> Option<RawInstruction> {
        let code = Code(memory);
        let code = ptr::from_ref(&code).cast();
        let mut instruction = RawInstruction::default();
        let decoded = unsafe { (self.raw.decode)(self.raw.user, code, at, &mut instruction) };

        decoded.then_some(instruction)
    }

    fn next(&self, at: u64, instruction: &RawInstruction) -> Option<u64> {
        let mut next = 0;
        let found = unsafe { (self.raw.next)(self.raw.user, at, instruction, &mut next) };

        found.then_some(next)
    }

    fn ends_block(&self, instruction: &RawInstruction) -> bool {
        unsafe { (self.raw.ends_block)(self.raw.user, instruction) }
    }

    fn begin_block(&mut self, builder: &mut FunctionBuilder, at: u64) {
        if let Some(begin_block) = self.raw.begin_block {
            unsafe { begin_block(self.raw.user, builder, at) };
        }
    }

    fn translate(&mut self, builder: &mut FunctionBuilder, instruction: &RawInstruction, at: u64) {
        unsafe { (self.raw.translate)(self.raw.user, builder, instruction, at) };
    }

    fn finish_block(&mut self, builder: &mut FunctionBuilder, next: u64) {
        unsafe { (self.raw.finish_block)(self.raw.user, builder, next) };
    }

    fn write_location(&self, state: &mut OpaqueState, at: u64) {
        if let Some(write_location) = self.raw.write_location {
            unsafe { write_location(self.raw.user, ptr::from_mut(state).cast(), at) };
        }
    }
}
