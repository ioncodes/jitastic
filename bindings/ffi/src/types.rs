use std::ffi::{CStr, CString, c_char};
use std::fmt::Display;
use std::marker::PhantomPinned;
use std::slice;

use jitastic::jit_gir::{Effects, Optimizations, Slot, SlotSet, Value};

use jitastic::Config;

pub struct OpaqueState {
    _bytes: [u8; 0],
    _pinned: PhantomPinned,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValuePair {
    pub result: Value,
    pub flags: Value,
}

impl From<(Value, Value)> for ValuePair {
    fn from((result, flags): (Value, Value)) -> Self {
        Self { result, flags }
    }
}

pub unsafe fn raw_slice<'a, T>(data: *const T, length: usize) -> &'a [T] {
    if data.is_null() || length == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(data, length) }
    }
}

pub unsafe fn text<'a>(text: *const c_char) -> &'a str {
    let text = unsafe { CStr::from_ptr(text) };
    text.to_str().expect("text is not valid UTF-8")
}

pub unsafe fn leak(name: *const c_char) -> &'static str {
    Box::leak(Box::from(unsafe { text(name) }))
}

pub fn c_string(text: impl Display) -> CString {
    let text = text.to_string().replace('\0', " ");
    CString::new(text).unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_value_none() -> Value {
    Value::NONE
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_value_is_none(value: Value) -> bool {
    value.is_none()
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_slot_set_empty() -> SlotSet {
    SlotSet::empty()
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_slot_set_all() -> SlotSet {
    SlotSet::all()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_slot_set_insert(set: *mut SlotSet, slot: Slot) {
    unsafe { &mut *set }.insert(slot);
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_effects_none() -> Effects {
    Effects::NONE
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_effects_all() -> Effects {
    Effects::ALL
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_config_default() -> Config {
    Config::default()
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_optimizations_default() -> Optimizations {
    Optimizations::default()
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_optimizations_none() -> Optimizations {
    Optimizations::NONE
}
