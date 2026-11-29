mod fuse_branch;
mod reuse_flags;

use jit_backend::passes::{forward_flags, schedule_flags};
use jit_gir::Optimizations;
use jit_mir::MachineFunction;

use crate::Instruction;

pub(crate) fn optimize(function: &mut MachineFunction<Instruction>, optimizations: Optimizations) {
    if optimizations.fuse_branch {
        let mut uses = Vec::new();

        schedule_flags(function);
        forward_flags(function, &mut uses);
        fuse_branch::run(function, &mut uses);
        reuse_flags::run(function);
    }
}
