use crate::{GuestLayout, GuestMemory, HostFunctions};

#[derive(Clone, Debug)]
pub struct Guest {
    pub layout: GuestLayout,
    pub host_functions: HostFunctions,
    pub memory: Option<GuestMemory>,
}
