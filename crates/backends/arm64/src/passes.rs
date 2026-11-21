mod forward_flags;
mod fuse_branch;
mod reuse_flags;
mod schedule_flags;

use jit_gir::Optimizations;
use jit_mir::MachineFunction;

use crate::Instruction;

pub(crate) fn optimize(function: &mut MachineFunction<Instruction>, optimizations: Optimizations) {
    if optimizations.fuse_branch {
        schedule_flags::run(function);
        forward_flags::run(function);
        fuse_branch::run(function);
        reuse_flags::run(function);
    }
}
