#![allow(
    clippy::useless_conversion,
    reason = "dynasm inserts conversions for dynamic registers"
)]

use std::fmt;
use std::mem::offset_of;

use dynasmrt::x64::X64Relocation;
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, VecAssembler};
use jit_gir::{Condition, MemoryAccess, MemoryAccessCallbacks};
use jit_mir::{Allocation, Emitter, MachineFunction, PhysicalRegister, RegisterClass};

use crate::{BinaryOperation, CallingConvention, Instruction};

pub const ALLOCATABLE_REGISTERS: [PhysicalRegister; 12] = [
    PhysicalRegister::integer(0),
    PhysicalRegister::integer(1),
    PhysicalRegister::integer(2),
    PhysicalRegister::integer(3),
    PhysicalRegister::integer(5),
    PhysicalRegister::integer(6),
    PhysicalRegister::integer(7),
    PhysicalRegister::integer(8),
    PhysicalRegister::integer(9),
    PhysicalRegister::integer(10),
    PhysicalRegister::integer(12),
    PhysicalRegister::integer(13),
];

pub type LoadMemory = unsafe extern "C" fn(*mut u8, u64, u32) -> u64;
pub type StoreMemory = unsafe extern "C" fn(*mut u8, u64, u32, u64);
pub type EntryPoint = unsafe extern "C" fn(*mut u8, *const MemoryAccessCallbacks);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssemblyError(pub String);

impl fmt::Display for AssemblyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AssemblyError {}

macro_rules! x64 {
    ($asm:expr; $($tokens:tt)*) => { dynasm::dynasm!($asm; .arch x64; $($tokens)*) };
}

struct Assembler<'a> {
    code: VecAssembler<X64Relocation>,
    epilogue: DynamicLabel,
    convention: CallingConvention,
    memory_access: Option<&'a MemoryAccess>,
    spill_base: i32,
    spill_count: usize,
}

pub fn assemble(
    function: &MachineFunction<Instruction>,
    allocation: &Allocation,
    convention: CallingConvention,
    memory_access: Option<&MemoryAccess>,
) -> Result<Vec<u8>, AssemblyError> {
    let spill_slots = allocation.spill_slots();

    if spill_slots.contains(&RegisterClass::Float) {
        return Err(AssemblyError(
            "floating-point spill slots are not supported yet".into(),
        ));
    }

    for index in 0..allocation.instruction_count() {
        for register in allocation.registers(index) {
            if !ALLOCATABLE_REGISTERS.contains(register) {
                return Err(AssemblyError(
                    "allocation uses a reserved or unsupported register".into(),
                ));
            }
        }
    }

    let spill_base = match convention {
        CallingConvention::Windows => 32,
        CallingConvention::SystemV => 0,
    };

    let spill_bytes = spill_slots.len() * 8;
    let frame = (spill_base + spill_bytes).next_multiple_of(16) + 8;

    if frame >= 4096 {
        return Err(AssemblyError(
            "stack frames requiring stack probes are not supported yet".into(),
        ));
    }

    let frame = frame as i32;
    let mut code = VecAssembler::new(0);
    let epilogue = code.new_dynamic_label();

    x64!(code; push rbx; push rbp; push r12; push r13; push r14; push r15);

    if convention == CallingConvention::Windows {
        x64!(code; push rsi; push rdi);
    }

    x64!(code; sub rsp, frame);

    match convention {
        CallingConvention::Windows => x64!(code; mov r15, rcx; mov r14, rdx),
        CallingConvention::SystemV => x64!(code; mov r15, rdi; mov r14, rsi),
    }

    let mut assembler = Assembler {
        code,
        epilogue,
        convention,
        memory_access,
        spill_base: spill_base as i32,
        spill_count: spill_slots.len(),
    };

    jit_mir::emit(function, allocation, &mut assembler)
        .map_err(|error| AssemblyError(error.to_string()))?;

    x64!(assembler.code; =>epilogue; add rsp, frame);

    if convention == CallingConvention::Windows {
        x64!(assembler.code; pop rdi; pop rsi);
    }

    x64!(assembler.code; pop r15; pop r14; pop r13; pop r12; pop rbp; pop rbx; ret);

    assembler
        .code
        .finalize()
        .map_err(|error| AssemblyError(error.to_string()))
}

impl Assembler<'_> {
    fn register(&self, register: PhysicalRegister) -> Result<u8, AssemblyError> {
        if !ALLOCATABLE_REGISTERS.contains(&register) {
            return Err(AssemblyError(
                "reserved or unsupported physical register".into(),
            ));
        }

        Ok(register.number())
    }

    fn spill_offset(&self, slot: u32) -> Result<i32, AssemblyError> {
        if slot as usize >= self.spill_count {
            return Err(AssemblyError("spill slot out of range".into()));
        }

        Ok(self.spill_base + slot as i32 * 8)
    }

    fn check_convention(&self, convention: CallingConvention) -> Result<(), AssemblyError> {
        if convention != self.convention {
            return Err(AssemblyError(
                "call convention differs from the function convention".into(),
            ));
        }

        Ok(())
    }

    fn memory_arguments(
        &mut self,
        size: u32,
        convention: CallingConvention,
    ) -> Result<(), AssemblyError> {
        self.check_convention(convention)?;

        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(AssemblyError("invalid memory access size".into()));
        }

        let user = offset_of!(MemoryAccessCallbacks, user_context) as i32;
        let first = convention.argument_register(0).unwrap().number();
        let third = convention.argument_register(2).unwrap().number();

        x64!(self.code; mov Rq(first), QWORD [r14 + user]; mov Rd(third), size as i32);

        Ok(())
    }

    fn load_memory(
        &mut self,
        size: u32,
        convention: CallingConvention,
    ) -> Result<(), AssemblyError> {
        match self.memory_access {
            Some(MemoryAccess::Callbacks(_)) => {
                self.memory_arguments(size, convention)?;

                let offset = offset_of!(MemoryAccessCallbacks, read) as i32;

                x64!(self.code; call QWORD [r14 + offset]);
            }
            None => return Err(AssemblyError("memory access is not configured".into())),
        }

        Ok(())
    }

    fn store_memory(
        &mut self,
        size: u32,
        convention: CallingConvention,
    ) -> Result<(), AssemblyError> {
        match self.memory_access {
            Some(MemoryAccess::Callbacks(_)) => {
                self.memory_arguments(size, convention)?;

                let offset = offset_of!(MemoryAccessCallbacks, write) as i32;

                x64!(self.code; call QWORD [r14 + offset]);
            }
            None => return Err(AssemblyError("memory access is not configured".into())),
        }

        Ok(())
    }
}

impl Emitter<Instruction> for Assembler<'_> {
    type Error = AssemblyError;

    fn emit_instruction(
        &mut self,
        instruction: &Instruction,
        registers: &[PhysicalRegister],
    ) -> Result<(), AssemblyError> {
        let register = |index: usize| registers[index].number();

        match *instruction {
            Instruction::Constant { bits, value, .. } => {
                let destination = register(0);

                match bits {
                    32 => x64!(self.code; mov Rd(destination), value as i32),
                    64 => x64!(self.code; mov Rq(destination), QWORD value as i64),
                    _ => return Err(AssemblyError("unsupported constant width".into())),
                }
            }
            Instruction::ContextAddress { .. } => {
                let destination = register(0);

                x64!(self.code; mov Rq(destination), r15);
            }
            Instruction::LoadContext { bits, offset, .. } => {
                let destination = register(0);

                match bits {
                    8 => x64!(self.code; movzx Rd(destination), BYTE [r15 + offset]),
                    32 => x64!(self.code; mov Rd(destination), DWORD [r15 + offset]),
                    64 => x64!(self.code; mov Rq(destination), QWORD [r15 + offset]),
                    _ => return Err(AssemblyError("unsupported context load width".into())),
                }
            }
            Instruction::StoreContext { bits, offset, .. } => {
                let source = register(0);

                match bits {
                    8 => x64!(self.code; mov BYTE [r15 + offset], Rb(source)),
                    32 => x64!(self.code; mov DWORD [r15 + offset], Rd(source)),
                    64 => x64!(self.code; mov QWORD [r15 + offset], Rq(source)),
                    _ => return Err(AssemblyError("unsupported context store width".into())),
                }
            }
            Instruction::Binary {
                operation, bits, ..
            } => {
                let destination = register(2);
                let right = register(1);

                match (bits, operation) {
                    (32, BinaryOperation::Add) => x64!(self.code; add Rd(destination), Rd(right)),
                    (64, BinaryOperation::Add) => x64!(self.code; add Rq(destination), Rq(right)),
                    (32, BinaryOperation::Subtract) => {
                        x64!(self.code; sub Rd(destination), Rd(right))
                    }
                    (64, BinaryOperation::Subtract) => {
                        x64!(self.code; sub Rq(destination), Rq(right))
                    }
                    (32, BinaryOperation::And) => x64!(self.code; and Rd(destination), Rd(right)),
                    (64, BinaryOperation::And) => x64!(self.code; and Rq(destination), Rq(right)),
                    (32, BinaryOperation::Or) => x64!(self.code; or Rd(destination), Rd(right)),
                    (64, BinaryOperation::Or) => x64!(self.code; or Rq(destination), Rq(right)),
                    (32, BinaryOperation::Xor) => x64!(self.code; xor Rd(destination), Rd(right)),
                    (64, BinaryOperation::Xor) => x64!(self.code; xor Rq(destination), Rq(right)),
                    _ => return Err(AssemblyError("unsupported arithmetic width".into())),
                }
            }
            Instruction::Compare {
                condition, bits, ..
            } => {
                let left = register(0);
                let right = register(1);
                let destination = register(2);

                match bits {
                    32 => x64!(self.code; cmp Rd(left), Rd(right)),
                    64 => x64!(self.code; cmp Rq(left), Rq(right)),
                    _ => return Err(AssemblyError("unsupported comparison width".into())),
                }

                match condition {
                    Condition::Eq => x64!(self.code; sete Rb(destination)),
                    Condition::Ne => x64!(self.code; setne Rb(destination)),
                    Condition::Ult => x64!(self.code; setb Rb(destination)),
                    Condition::Ule => x64!(self.code; setbe Rb(destination)),
                    Condition::Ugt => x64!(self.code; seta Rb(destination)),
                    Condition::Uge => x64!(self.code; setae Rb(destination)),
                    Condition::Slt => x64!(self.code; setl Rb(destination)),
                    Condition::Sle => x64!(self.code; setle Rb(destination)),
                    Condition::Sgt => x64!(self.code; setg Rb(destination)),
                    Condition::Sge => x64!(self.code; setge Rb(destination)),
                }

                x64!(self.code; movzx Rd(destination), Rb(destination));
            }
            Instruction::Select { bits, .. } => {
                let condition = register(0);
                let on_true = register(1);
                let destination = register(3);

                x64!(self.code; test Rd(condition), Rd(condition));

                match bits {
                    32 => x64!(self.code; cmovne Rd(destination), Rd(on_true)),
                    64 => x64!(self.code; cmovne Rq(destination), Rq(on_true)),
                    _ => return Err(AssemblyError("unsupported select width".into())),
                }
            }
            Instruction::LoadMemory {
                size, convention, ..
            } => self.load_memory(size, convention)?,
            Instruction::StoreMemory {
                size, convention, ..
            } => self.store_memory(size, convention)?,
            Instruction::Call {
                address,
                return_bits,
                convention,
                ..
            } => {
                self.check_convention(convention)?;

                if address == 0 || !matches!(return_bits, 0 | 32 | 64) {
                    return Err(AssemblyError("invalid host call".into()));
                }

                x64!(self.code; mov r11, QWORD address as i64; call r11);

                if return_bits == 32 {
                    x64!(self.code; mov eax, eax);
                }
            }
            Instruction::ReturnIf { .. } => {
                let condition = register(0);
                let epilogue = self.epilogue;

                x64!(self.code; test Rd(condition), Rd(condition); jnz =>epilogue);
            }
            Instruction::Return => {
                let epilogue = self.epilogue;

                x64!(self.code; jmp =>epilogue);
            }
        }

        Ok(())
    }

    fn emit_move(
        &mut self,
        from: PhysicalRegister,
        to: PhysicalRegister,
    ) -> Result<(), AssemblyError> {
        let from = self.register(from)?;
        let to = self.register(to)?;

        x64!(self.code; mov Rq(to), Rq(from));

        Ok(())
    }

    fn emit_spill(&mut self, from: PhysicalRegister, slot: u32) -> Result<(), AssemblyError> {
        let from = self.register(from)?;
        let offset = self.spill_offset(slot)?;

        x64!(self.code; mov QWORD [rsp + offset], Rq(from));

        Ok(())
    }

    fn emit_reload(&mut self, slot: u32, to: PhysicalRegister) -> Result<(), AssemblyError> {
        let to = self.register(to)?;
        let offset = self.spill_offset(slot)?;

        x64!(self.code; mov Rq(to), QWORD [rsp + offset]);

        Ok(())
    }
}
