mod fuse_branch;
mod reuse_flags;

use jit_backend::passes::{forward_flags, schedule_flags};
use jit_gir::Optimizations;
use jit_mir::MachineFunction;

use crate::Instruction;

pub(crate) fn optimize(function: &mut MachineFunction<Instruction>, optimizations: Optimizations) {
    if !optimizations.fuse_branch {
        return;
    }

    let flags_used = function.instructions.iter().any(|instruction| {
        matches!(
            instruction,
            Instruction::TestFlags { .. }
                | Instruction::Select { .. }
                | Instruction::Compare { .. }
                | Instruction::ReturnIf { .. }
                | Instruction::JumpIf { .. }
                | Instruction::CallIf { .. }
        )
    });

    if !flags_used {
        return;
    }

    let mut uses = Vec::new();

    schedule_flags(function);
    forward_flags(function, &mut uses);
    fuse_branch::run(function, &mut uses);
    reuse_flags::run(function);
}
