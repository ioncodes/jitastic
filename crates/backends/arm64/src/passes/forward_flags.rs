use jit_mir::{MachineFunction, MachineInstruction, VirtualRegister};

use crate::{FlagValue, Instruction, Predicate};

pub(super) fn run(function: &mut MachineFunction<Instruction>) {
    let mut uses = vec![0u32; function.registers.len()];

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
        let flags = match function.instructions[index] {
            Instruction::Binary {
                output_flags: Some(FlagValue::Saved(flags)),
                ..
            }
            | Instruction::Carry {
                output_flags: Some(FlagValue::Saved(flags)),
                ..
            } => flags,
            _ => continue,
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

fn can_forward(instructions: &[Instruction], flags: VirtualRegister, uses: u32) -> bool {
    let mut found = 0;

    for instruction in instructions {
        if instruction.flags_use() == Some(FlagValue::Saved(flags)) {
            found += 1;

            if matches!(
                instruction,
                Instruction::ReturnIf { .. } | Instruction::JumpIf { .. }
            ) {
                break;
            }
        } else if !instruction.preserves_flags() {
            break;
        }
    }

    found != 0 && found == uses
}

fn forward(instruction: &mut Instruction, flags: VirtualRegister) -> bool {
    let value = match instruction {
        Instruction::Binary {
            output_flags: Some(value),
            ..
        }
        | Instruction::Carry {
            output_flags: Some(value),
            ..
        }
        | Instruction::TestFlags { flags: value, .. }
        | Instruction::Select {
            condition: Predicate::Flags { value, .. },
            ..
        }
        | Instruction::ReturnIf {
            condition: Predicate::Flags { value, .. },
            ..
        }
        | Instruction::JumpIf {
            condition: Predicate::Flags { value, .. },
            ..
        } => value,
        _ => return false,
    };

    if *value != FlagValue::Saved(flags) {
        return false;
    }

    *value = FlagValue::Native(flags);
    true
}
