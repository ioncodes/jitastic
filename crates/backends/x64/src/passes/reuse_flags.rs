use jit_backend::passes::FlagInstruction;
use jit_gir::Condition;
use jit_mir::{MachineFunction, MachineInstruction, VirtualRegister};

use crate::{BinaryOperation, Comparison, Instruction, Predicate, Source};

#[derive(Clone, Copy)]
enum Available {
    Comparison(Comparison),
    Zero { result: VirtualRegister, bits: u32 },
}

pub(super) fn run(function: &mut MachineFunction<Instruction>) {
    let mut available = None;

    for instruction in &mut function.instructions {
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
                comparison.reuse_flags = match available {
                    Some(Available::Comparison(previous)) => {
                        previous.bits == comparison.bits
                            && previous.left == comparison.left
                            && previous.right == comparison.right
                    }
                    Some(Available::Zero { result, bits }) => {
                        comparison.bits == bits
                            && comparison.left == result
                            && comparison.right == Source::Immediate(0)
                            && matches!(comparison.condition, Condition::Eq | Condition::Ne)
                    }
                    None => false,
                };

                if !comparison.reuse_flags {
                    available = Some(Available::Comparison(*comparison));
                }
            }
            Instruction::Binary {
                operation: BinaryOperation::Xor,
                output_flags: None,
                right: Source::Immediate(-1),
                ..
            }
            | Instruction::Binary {
                operation: BinaryOperation::And,
                output_flags: None,
                right: Source::Immediate(0xff | 0xffff),
                ..
            } => {
                available = None;
                continue;
            }
            Instruction::Binary {
                operation:
                    BinaryOperation::Add
                    | BinaryOperation::Subtract
                    | BinaryOperation::And
                    | BinaryOperation::Or
                    | BinaryOperation::Xor,
                destination,
                bits,
                ..
            }
            | Instruction::Carry {
                destination, bits, ..
            } => {
                available = Some(Available::Zero {
                    result: *destination,
                    bits: *bits,
                });
                continue;
            }
            _ if !instruction.preserves_flags() => available = None,
            _ => {}
        }

        if matches!(
            instruction,
            Instruction::JumpIf { .. } | Instruction::ReturnIf { .. }
        ) {
            available = None;
            continue;
        }

        let Some(current) = available else {
            continue;
        };

        instruction.operands(|operand| {
            if operand.is_use() {
                return;
            }

            let register = operand.register();
            let overwritten = match current {
                Available::Comparison(comparison) => {
                    comparison.left == register || comparison.right == Source::Register(register)
                }
                Available::Zero { result, .. } => result == register,
            };

            if overwritten {
                available = None;
            }
        });
    }
}
