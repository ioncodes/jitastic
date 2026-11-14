use jit_gir::Condition;
use jit_mir::{MachineFunction, MachineInstruction, VirtualRegister};

use crate::{FlagValue, Instruction, Predicate, Source};

pub(super) fn run(function: &mut MachineFunction<Instruction>) {
    let mut order = Vec::new();

    for consumer in 0..function.instructions.len() {
        let source = match function.instructions[consumer] {
            Instruction::TestFlags {
                flags: FlagValue::Saved(register),
                ..
            } => register,
            Instruction::Compare { comparison, .. }
            | Instruction::Select {
                condition: Predicate::Compare(comparison),
                ..
            }
            | Instruction::JumpIf {
                condition: Predicate::Compare(comparison),
                ..
            }
            | Instruction::ReturnIf {
                condition: Predicate::Compare(comparison),
                ..
            } if comparison.right == Source::Immediate(0)
                && matches!(comparison.condition, Condition::Eq | Condition::Ne) =>
            {
                comparison.left
            }
            _ => continue,
        };

        let Some(producer) = sink(function, consumer, source, &mut order) else {
            continue;
        };

        if let Instruction::TestFlags {
            flags: FlagValue::Saved(register),
            ..
        } = function.instructions[producer]
        {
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

fn sink(
    function: &mut MachineFunction<Instruction>,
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

            if !movable(instruction) {
                return None;
            }
        }

        return None;
    };

    let instruction = &function.instructions[producer];

    if !matches!(
        instruction,
        Instruction::Binary { .. }
            | Instruction::Carry { .. }
            | Instruction::TestFlags {
                flags: FlagValue::Saved(_),
                ..
            }
    ) || !movable(instruction)
    {
        return None;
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

fn movable(instruction: &Instruction) -> bool {
    matches!(
        instruction,
        Instruction::Constant { .. }
            | Instruction::LoadContext { .. }
            | Instruction::ContextAddress { .. }
            | Instruction::Binary {
                output_flags: None | Some(FlagValue::Saved(_)),
                ..
            }
            | Instruction::Carry {
                output_flags: None | Some(FlagValue::Saved(_)),
                ..
            }
            | Instruction::Compare { .. }
            | Instruction::TestFlags {
                flags: FlagValue::Saved(_),
                ..
            }
            | Instruction::Select {
                condition: Predicate::Compare(_),
                ..
            }
            | Instruction::ByteSwap { .. }
            | Instruction::ZeroExtend { .. }
            | Instruction::SignExtend { .. }
    )
}
