//! The instruction set independent half of the jitastic backends. Each backend crate implements
//! [`Backend`] and exposes the generic types with its backend filled in.

mod backend;
mod error;
pub mod fault;
mod instruction;
mod jit;
pub mod link;
pub mod lower;
pub mod passes;
mod patch;
mod trampoline;

pub use backend::Backend;
pub use error::*;
pub use instruction::*;
pub use jit::*;
pub use link::EntryPoint;
pub use patch::*;
pub use trampoline::*;

#[doc(hidden)]
pub use jit_mir as __mir;
