mod builder;
mod form;
mod frontend;
mod guest;
mod host;
mod ir;
mod layout;
mod memory;
mod optimizations;
pub mod passes;
mod types;

#[cfg(feature = "verify-ir")]
mod verify;

pub use builder::*;
pub use form::*;
pub use frontend::*;
pub use guest::*;
pub use host::*;
pub use ir::*;
pub use layout::*;
pub use memory::*;
pub use optimizations::*;
pub use types::*;

#[cfg(feature = "verify-ir")]
pub use verify::{VerifyError, verify};
