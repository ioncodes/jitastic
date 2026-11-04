use crate::{GuestLayout, GuestMemory, HostFunctions, Slot};

#[derive(Clone, Debug)]
pub struct Guest {
    pub layout: GuestLayout,
    pub host_functions: HostFunctions,
    pub memory: Option<GuestMemory>,
    pub program_counter: Option<Slot>,
}
