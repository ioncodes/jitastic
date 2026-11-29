use jit_mir::{MachineFunction, VirtualRegister};

use super::FlagInstruction;
use crate::FlagValue;

/// Forwards saved flags to their consumers when the host flags survive until
/// the last consumer.
///
/// `uses` receives the use count of every register.
pub fn run<I: FlagInstruction>(function: &mut MachineFunction<I>, uses: &mut Vec<u32>) {
    uses.clear();
    uses.resize(function.registers.len(), 0);

    for instruction in &function.instructions {
        instruction.operands(|operand| {
            if operand.is_use() {
                uses[operand.register().index()] += 1;
            }
        });

        if let Some(FlagValue::Native(flags)) = instruction.flags_use() {
            uses[flags.index()] += 1;
        }
    }

    for index in 0..function.instructions.len() {
        let Some(Some(FlagValue::Saved(flags))) = function.instructions[index].arithmetic_flags()
        else {
            continue;
        };
        let mut remaining = uses[flags.index()];

        if !can_forward(&function.instructions[index + 1..], flags, remaining) {
            continue;
        }

        forward(&mut function.instructions[index], flags);

        for instruction in &mut function.instructions[index + 1..] {
            if forward(instruction, flags) {
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
    }
}

fn can_forward<I: FlagInstruction>(instructions: &[I], flags: VirtualRegister, uses: u32) -> bool {
    let mut found = 0;

    for instruction in instructions {
        if instruction.flags_use() == Some(FlagValue::Saved(flags)) {
            found += 1;

            if instruction.is_conditional_exit() {
                break;
            }
        } else if !instruction.preserves_flags() {
            break;
        }
    }

    found != 0 && found == uses
}

fn forward<I: FlagInstruction>(instruction: &mut I, flags: VirtualRegister) -> bool {
    let Some(value) = instruction.forwardable_flags() else {
        return false;
    };

    if *value != FlagValue::Saved(flags) {
        return false;
    }

    *value = FlagValue::Native(flags);
    true
}
