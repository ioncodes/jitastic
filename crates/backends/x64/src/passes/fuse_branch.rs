use std::collections::BTreeMap;

use jit_backend::passes::FlagInstruction;
use jit_gir::{Condition, FlagCondition};
use jit_mir::MachineFunction;

use crate::{Comparison, Instruction, Predicate, Source};

/// Folds flag tests and loads into the branches and selects that consume
/// them.
///
/// `uses` holds the use counts that flag forwarding left behind.
pub(super) fn run(function: &mut MachineFunction<Instruction>, uses: &mut [u32]) {
    let mut removed = Vec::new();

    for index in 0..function.instructions.len() {
        let comparison = match function.instructions[index] {
            Instruction::Select {
                condition: Predicate::Compare(comparison),
                ..
            }
            | Instruction::ReturnIf {
                condition: Predicate::Compare(comparison),
                ..
            }
            | Instruction::JumpIf {
                condition: Predicate::Compare(comparison),
                ..
            } => comparison,
            _ => continue,
        };

        if let Some((test, predicate)) = find_flags_test(function, index, comparison) {
            match &mut function.instructions[index] {
                Instruction::Select { condition, .. }
                | Instruction::ReturnIf { condition, .. }
                | Instruction::JumpIf { condition, .. } => *condition = predicate,
                _ => unreachable!(),
            }

            uses[comparison.left.index()] -= 1;
            if uses[comparison.left.index()] == 0 {
                removed.push(test);
            }
            continue;
        }

        let Instruction::JumpIf {
            condition: Predicate::Compare(condition),
            target,
            ..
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
                | Instruction::StoreBigEndian { .. }
                | Instruction::StoreMemory { .. }
                | Instruction::LoadMemory { .. }
                | Instruction::Call { .. }
                | Instruction::CallIf { .. } => break,
                _ => {}
            }
        }

        let Some((earlier, address, size)) = load else {
            continue;
        };

        let Instruction::JumpIf { stores, .. } = &mut function.instructions[index] else {
            unreachable!();
        };

        let stores = std::mem::take(stores);

        function.instructions[index] = Instruction::JumpIfMemory {
            address,
            size,
            condition: condition.condition,
            target,
            stores,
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

fn find_flags_test(
    function: &MachineFunction<Instruction>,
    consumer: usize,
    comparison: Comparison,
) -> Option<(usize, Predicate)> {
    if comparison.right != Source::Immediate(0)
        || !matches!(comparison.condition, Condition::Eq | Condition::Ne)
    {
        return None;
    }

    for index in (0..consumer).rev() {
        let instruction = &function.instructions[index];

        if let Instruction::TestFlags {
            flags,
            condition,
            destination,
        } = *instruction
            && destination == comparison.left
        {
            let condition = if comparison.condition == Condition::Eq {
                invert(condition)
            } else {
                condition
            };

            return Some((
                index,
                Predicate::Flags {
                    value: flags,
                    condition,
                },
            ));
        }

        if !instruction.preserves_flags() {
            break;
        }
    }

    None
}

fn invert(condition: FlagCondition) -> FlagCondition {
    match condition {
        FlagCondition::Zero => FlagCondition::NotZero,
        FlagCondition::NotZero => FlagCondition::Zero,
        FlagCondition::Carry => FlagCondition::NotCarry,
        FlagCondition::NotCarry => FlagCondition::Carry,
        FlagCondition::Negative => FlagCondition::NotNegative,
        FlagCondition::NotNegative => FlagCondition::Negative,
        FlagCondition::Overflow => FlagCondition::NotOverflow,
        FlagCondition::NotOverflow => FlagCondition::Overflow,
        FlagCondition::Less => FlagCondition::GreaterEqual,
        FlagCondition::GreaterEqual => FlagCondition::Less,
        FlagCondition::LessEqual => FlagCondition::Greater,
        FlagCondition::Greater => FlagCondition::LessEqual,
    }
}
