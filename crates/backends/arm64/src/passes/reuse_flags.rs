use jit_gir::Condition;
use jit_mir::{MachineFunction, MachineInstruction, VirtualRegister};

use crate::{BinaryOperation, Comparison, Instruction, Predicate, Source};

#[derive(Clone, Copy)]
struct Zero {
    index: usize,
    result: VirtualRegister,
    bits: u32,
    committed: bool,
}

#[derive(Clone, Copy, Default)]
struct Available {
    comparison: Option<Comparison>,
    zero: Option<Zero>,
}

fn preserves_flags(instruction: &Instruction) -> bool {
    if instruction.preserves_flags() {
        return true;
    }

    match instruction {
        Instruction::Binary {
            operation,
            output_flags: None,
            ..
        } => !matches!(
            operation,
            BinaryOperation::Add | BinaryOperation::Subtract | BinaryOperation::And
        ),
        Instruction::LoadDirect { .. }
        | Instruction::StoreDirect { .. }
        | Instruction::StoreDirectZero { .. }
        | Instruction::ExtractBits { .. }
        | Instruction::InsertBits { .. }
        | Instruction::LoadHost { .. }
        | Instruction::StoreHost { .. }
        | Instruction::ByteSwap { .. }
        | Instruction::ZeroExtend { .. }
        | Instruction::SignExtend { .. }
        | Instruction::CountLeadingZeros { .. }
        | Instruction::ExtractLane { .. }
        | Instruction::Shuffle { .. } => true,
        _ => false,
    }
}

pub(super) fn run(function: &mut MachineFunction<Instruction>) {
    let mut available = Available::default();

    for index in 0..function.instructions.len() {
        let mut promote = None;
        let instruction = &mut function.instructions[index];

        match instruction {
            Instruction::Compare { comparison, .. }
            | Instruction::Select {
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
            } => {
                let same_comparison = available.comparison.is_some_and(|previous| {
                    previous.bits == comparison.bits
                        && previous.left == comparison.left
                        && previous.right == comparison.right
                });
                let zero_test = available.zero.filter(|zero| {
                    comparison.bits == zero.bits
                        && comparison.left == zero.result
                        && comparison.right == Source::Immediate(0)
                        && matches!(comparison.condition, Condition::Eq | Condition::Ne)
                });

                if same_comparison {
                    comparison.reuse_flags = true;
                    available.zero = available.zero.filter(|zero| zero.committed);
                } else if let Some(zero) = zero_test {
                    comparison.reuse_flags = true;

                    if !zero.committed {
                        promote = Some(zero.index);
                        available.zero = Some(Zero {
                            committed: true,
                            ..zero
                        });
                        available.comparison = None;
                    }
                } else {
                    comparison.reuse_flags = false;
                    available = Available {
                        comparison: Some(*comparison),
                        zero: None,
                    };
                }
            }
            Instruction::Binary {
                operation: BinaryOperation::Add | BinaryOperation::Subtract | BinaryOperation::And,
                destination,
                bits,
                output_flags,
                ..
            } => {
                let committed = output_flags.is_some();

                if committed {
                    available.comparison = None;
                }

                available.zero = Some(Zero {
                    index,
                    result: *destination,
                    bits: *bits,
                    committed,
                });
            }
            Instruction::Carry {
                destination, bits, ..
            } => {
                available = Available {
                    comparison: None,
                    zero: Some(Zero {
                        index,
                        result: *destination,
                        bits: *bits,
                        committed: true,
                    }),
                };
            }
            _ if !preserves_flags(instruction) => available = Available::default(),
            _ => {}
        }

        if let Some(producer) = promote
            && let Instruction::Binary { sets_zero, .. } = &mut function.instructions[producer]
        {
            *sets_zero = true;
        }

        let instruction = &function.instructions[index];

        if matches!(
            instruction,
            Instruction::JumpIf { .. } | Instruction::ReturnIf { .. }
        ) {
            available = Available::default();
            continue;
        }

        instruction.operands(|operand| {
            if operand.is_use() {
                return;
            }

            let register = operand.register();

            if let Some(comparison) = available.comparison
                && (comparison.left == register || comparison.right == Source::Register(register))
            {
                available.comparison = None;
            }

            if let Some(zero) = available.zero
                && zero.result == register
                && zero.index != index
            {
                available.zero = None;
            }
        });
    }
}
