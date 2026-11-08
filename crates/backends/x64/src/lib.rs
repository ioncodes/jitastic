mod active;

pub use active::handle_fault;

mod emit;
mod fault;
mod instruction;
mod jit;
mod link;
mod lower;
mod passes;
mod patch;
mod stub;
mod trampoline;

#[cfg(feature = "disasm")]
mod disasm;

pub use emit::*;
pub use instruction::*;
pub use jit::*;
pub use lower::*;
pub use patch::{FaultError, FaultResult, FaultStatistics, PatchError, PatchKind, PatchSite};
pub use trampoline::{Trampoline, TrampolineInstance, collect_trampolines};

#[cfg(feature = "disasm")]
pub use disasm::*;
