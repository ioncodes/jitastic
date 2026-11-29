use std::ffi::c_char;

use jitastic::jit_gir::{
    Effects, Endian, Guest, GuestLayoutBuilder, GuestMemory, HostFunction, HostFunctionId,
    HostFunctions, Slot, Type,
};

use crate::types::{c_string, leak, raw_slice};

pub type HostFn = unsafe extern "C" fn();

#[derive(Default)]
pub struct CGuest {
    layout: GuestLayoutBuilder,
    pub(crate) host_functions: HostFunctions,
    memory: Option<GuestMemory>,
}

impl CGuest {
    pub fn build(&self) -> Guest {
        Guest {
            layout: self.layout.clone().build(),
            host_functions: self.host_functions.clone(),
            memory: self.memory,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn jit_guest_new() -> *mut CGuest {
    Box::into_raw(Box::default())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_guest_free(guest: *mut CGuest) {
    if !guest.is_null() {
        drop(unsafe { Box::from_raw(guest) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_guest_add_slot(
    guest: *mut CGuest,
    name: *const c_char,
    ty: Type,
    offset: usize,
) -> Slot {
    let guest = unsafe { &mut *guest };
    guest.layout.add_slot(unsafe { leak(name) }, ty, offset)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_guest_add_narrow_slot(
    guest: *mut CGuest,
    name: *const c_char,
    ty: Type,
    size: u32,
    offset: usize,
) -> Slot {
    let guest = unsafe { &mut *guest };
    let name = unsafe { leak(name) };

    guest.layout.add_narrow_slot(name, ty, size, offset)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_guest_add_host(
    guest: *mut CGuest,
    name: *const c_char,
    function: HostFn,
    parameters: *const Type,
    parameter_count: usize,
    return_type: Type,
    effects: Effects,
) -> HostFunctionId {
    let guest = unsafe { &mut *guest };
    let parameters = unsafe { raw_slice(parameters, parameter_count) }.to_vec();

    let function = HostFunction {
        name: unsafe { leak(name) },
        address: function as usize,
        parameters,
        return_type,
        effects,
    };

    unsafe { guest.host_functions.register_raw(function) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_guest_set_memory(
    guest: *mut CGuest,
    endian: Endian,
    address_bits: u8,
) {
    let guest = unsafe { &mut *guest };

    guest.memory = Some(GuestMemory {
        endian,
        address_bits,
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_guest_display(guest: *const CGuest) -> *mut c_char {
    let guest = unsafe { &*guest }.build();
    let text = format_args!("{}{}", guest.layout, guest.host_functions);
    c_string(text).into_raw()
}
