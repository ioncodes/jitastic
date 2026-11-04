mod fuse_branch;

use jit_gir::Optimizations;
use jit_mir::MachineFunction;

use crate::Instruction;

pub(crate) fn optimize(function: &mut MachineFunction<Instruction>, optimizations: Optimizations) {
    if optimizations.fuse_branch {
        fuse_branch::run(function);
    }
}
