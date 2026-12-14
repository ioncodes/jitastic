use jit_gir::Condition;
use jit_mir::{MachineFunction, VirtualRegister};

use super::FlagInstruction;
use crate::{FlagValue, Source};

pub fn run<I: FlagInstruction>(function: &mut MachineFunction<I>) {
    let mut order = Vec::new();

    for consumer in 0..function.instructions.len() {
        let instruction = &function.instructions[consumer];
        let source = match (instruction.tested_flags(), instruction.comparison()) {
            (Some(FlagValue::Saved(register)), _) => register,
            (_, Some(comparison))
                if comparison.right == Source::Immediate(0)
                    && matches!(comparison.condition, Condition::Eq | Condition::Ne) =>
            {
                comparison.left
            }
            _ => continue,
        };

        let Some(producer) = sink(function, consumer, source, &mut order) else {
            continue;
        };

        if let Some(FlagValue::Saved(register)) = function.instructions[producer].tested_flags() {
            sink(function, producer, register, &mut order);
        }
    }

    if order.is_empty() {
        return;
    }

    let mut comments = std::mem::take(&mut function.instruction_comments);

    for (index, original) in order.into_iter().enumerate() {
        if let Some(comment) = comments.remove(&(original as u32)) {
            function.instruction_comments.insert(index as u32, comment);
        }
    }
}

fn sink<I: FlagInstruction>(
    function: &mut MachineFunction<I>,
    consumer: usize,
    source: VirtualRegister,
    order: &mut Vec<usize>,
) -> Option<usize> {
    let producer = 'search: {
        for index in (consumer.saturating_sub(16)..consumer).rev() {
            let instruction = &function.instructions[index];
            let mut defines = false;

            instruction.operands(|operand| {
                defines |= !operand.is_use() && operand.register() == source;
            });

            if defines {
                break 'search index;
            }

            if !instruction.is_movable() {
                return None;
            }
        }

        return None;
    };

    let instruction = &function.instructions[producer];
    let produces_flags = instruction.arithmetic_flags().is_some()
        || matches!(instruction.tested_flags(), Some(FlagValue::Saved(_)));

    if !produces_flags || !instruction.is_movable() {
        return None;
    }

    if producer + 1 == consumer {
        return Some(producer);
    }

    let mut inputs = Vec::new();
    let mut outputs = Vec::new();

    instruction.operands(|operand| {
        if operand.is_use() {
            inputs.push(operand.register());
        } else {
            outputs.push(operand.register());
        }
    });

    let mut clobbered = false;

    for instruction in &function.instructions[producer + 1..consumer] {
        let mut dependency = false;

        instruction.operands(|operand| {
            let register = operand.register();
            dependency |=
                outputs.contains(&register) || (!operand.is_use() && inputs.contains(&register));
        });

        if dependency {
            return None;
        }

        clobbered |= !instruction.preserves_flags();
    }

    if !clobbered {
        return Some(producer);
    }

    if order.is_empty() {
        order.extend(0..function.instructions.len());
    }

    function.instructions[producer..consumer].rotate_left(1);
    order[producer..consumer].rotate_left(1);

    Some(consumer - 1)
}
