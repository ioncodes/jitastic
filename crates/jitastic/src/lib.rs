//! The backend for the host architecture, with `jit_gir` and `jit_rt` re-exported.

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("jitastic only has native backends for x86_64 and aarch64");

pub use jit_gir;
pub use jit_rt;

#[cfg(target_arch = "aarch64")]
pub use arm64::*;
#[cfg(target_arch = "x86_64")]
pub use x64::*;
