use std::collections::BTreeMap;

use jit_gir::Condition;
use jit_mir::{MachineFunction, MachineInstruction};

use crate::{Instruction, Source};

pub(super) fn run(function: &mut MachineFunction<Instruction>) {
    let mut uses = vec![0u32; function.registers.len()];

    for instruction in &function.instructions {
        instruction.operands(|operand| {
            if operand.is_use() {
                uses[operand.register().index()] += 1;
            }
        });
    }

    let mut removed = Vec::new();

    for index in 0..function.instructions.len() {
        let Instruction::JumpIf {
            condition,
            target,
            pc,
        } = function.instructions[index]
        else {
            continue;
        };

        if condition.right != Source::Immediate(0)
            || !matches!(condition.condition, Condition::Eq | Condition::Ne)
            || uses[condition.left.index()] != 1
        {
            continue;
        }

        let mut load = None;

        for earlier in (0..index).rev() {
            match function.instructions[earlier] {
                Instruction::LoadDirect {
                    destination,
                    address,
                    size,
                    ..
                } if destination == condition.left => {
                    load = Some((earlier, address, size));

                    break;
                }
                Instruction::StoreDirect { .. }
                | Instruction::StoreMemory { .. }
                | Instruction::LoadMemory { .. }
                | Instruction::Call { .. } => break,
                _ => {}
            }
        }

        let Some((earlier, address, size)) = load else {
            continue;
        };

        function.instructions[index] = Instruction::JumpIfMemory {
            address,
            size,
            condition: condition.condition,
            target,
            pc,
        };

        removed.push(earlier);
    }

    if removed.is_empty() {
        return;
    }

    removed.sort_unstable();

    for &index in removed.iter().rev() {
        function.instructions.remove(index);
    }

    let comments = std::mem::take(&mut function.instruction_comments);
    let mut remapped = BTreeMap::new();

    for (index, comment) in comments {
        let index = index as usize;

        if removed.binary_search(&index).is_ok() {
            continue;
        }

        let shift = removed.partition_point(|&removed| removed < index);
        remapped.insert((index - shift) as u32, comment);
    }

    function.instruction_comments = remapped;
}
