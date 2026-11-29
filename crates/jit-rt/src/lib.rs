//! Executable code memory and guest memory descriptions for jitastic.
#[cfg(not(target_family = "wasm"))]
mod arena;
mod memory;
#[cfg(not(target_family = "wasm"))]
mod os;

#[cfg(not(target_family = "wasm"))]
pub use arena::CodeArena;
pub use memory::*;
