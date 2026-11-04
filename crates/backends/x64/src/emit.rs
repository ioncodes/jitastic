use std::fmt;
use std::mem::offset_of;

use iced_x86::code_asm::*;
use iced_x86::{Code, Encoder, IcedError};
use jit_gir::{Condition, MemoryAccess, MemoryAccessCallbacks};
use jit_mir::{
    Allocation, Edit, Emitter, MachineFunction, PhysicalRegister, RegisterClass, RegisterSet,
};

use crate::{BinaryOperation, CallingConvention, Comparison, Instruction, Source};

pub const ALLOCATABLE_REGISTERS: [PhysicalRegister; 12] = [
    PhysicalRegister::integer(0),
    PhysicalRegister::integer(1),
    PhysicalRegister::integer(2),
    PhysicalRegister::integer(8),
    PhysicalRegister::integer(9),
    PhysicalRegister::integer(10),
    PhysicalRegister::integer(6),
    PhysicalRegister::integer(7),
    PhysicalRegister::integer(3),
    PhysicalRegister::integer(5),
    PhysicalRegister::integer(12),
    PhysicalRegister::integer(13),
];

pub type EntryPoint = unsafe extern "C" fn(*mut u8, *const MemoryAccessCallbacks);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssemblyError(pub String);

impl fmt::Display for AssemblyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AssemblyError {}

impl From<IcedError> for AssemblyError {
    fn from(error: IcedError) -> Self {
        Self(error.to_string())
    }
}

const GPR8: [AsmRegister8; 16] = [
    al, cl, dl, bl, spl, bpl, sil, dil, r8b, r9b, r10b, r11b, r12b, r13b, r14b, r15b,
];

const GPR32: [AsmRegister32; 16] = [
    eax, ecx, edx, ebx, esp, ebp, esi, edi, r8d, r9d, r10d, r11d, r12d, r13d, r14d, r15d,
];

const GPR64: [AsmRegister64; 16] = [
    rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15,
];

macro_rules! sized {
    ($bits:expr, $message:literal, |$gpr:ident| $body:expr) => {
        match $bits {
            32 => {
                let $gpr = GPR32;
                $body
            }
            64 => {
                let $gpr = GPR64;
                $body
            }
            _ => return Err(AssemblyError($message.into())),
        }
    };
}

struct Assembler<'a> {
    code: CodeAssembler,
    encoder: Encoder,
    length: usize,
    fixups: Vec<usize>,
    convention: CallingConvention,
    memory_access: Option<&'a MemoryAccess>,
    spill_base: i32,
    spill_count: usize,
    remaining: usize,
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

    let mut used: RegisterSet = [PhysicalRegister::integer(14), PhysicalRegister::integer(15)]
        .into_iter()
        .collect();

    for index in 0..allocation.instruction_count() {
        for &register in allocation.registers(index) {
            if !ALLOCATABLE_REGISTERS.contains(&register) {
                return Err(AssemblyError(
                    "allocation uses a reserved or unsupported register".into(),
                ));
            }

            used.insert(register);
        }

        for &edit in allocation.edits(index) {
            match edit {
                Edit::Move { from, to } => {
                    used.insert(from);
                    used.insert(to);
                }
                Edit::Spill { from, .. } => used.insert(from),
                Edit::Reload { to, .. } => used.insert(to),
            }
        }
    }

    let clobbers = convention.clobbers();

    let saved: Vec<_> = used
        .iter()
        .filter(|&register| !clobbers.contains(register))
        .map(|register| GPR64[usize::from(register.number())])
        .collect();

    let spill_base = match convention {
        CallingConvention::Windows => 32,
        CallingConvention::SystemV => 0,
    };

    let spill_bytes = spill_slots.len() * 8;
    let pushed = saved.len() * 8;
    let frame = (spill_base + spill_bytes + pushed + 8).next_multiple_of(16) - pushed - 8;

    if frame >= 4096 {
        return Err(AssemblyError(
            "stack frames requiring stack probes are not supported yet".into(),
        ));
    }

    let frame = frame as i32;

    let mut assembler = Assembler {
        code: CodeAssembler::new(64)?,
        encoder: Encoder::try_with_capacity(64, function.instructions.len() * 8 + 32)?,
        length: 0,
        fixups: Vec::new(),
        convention,
        memory_access,
        spill_base: spill_base as i32,
        spill_count: spill_slots.len(),
        remaining: function.instructions.len(),
    };

    for &register in &saved {
        assembler.code.push(register)?;
    }

    if frame != 0 {
        assembler.code.sub(rsp, frame)?;
    }

    match convention {
        CallingConvention::Windows => {
            assembler.code.mov(r15, rcx)?;
            assembler.code.mov(r14, rdx)?;
        }
        CallingConvention::SystemV => {
            assembler.code.mov(r15, rdi)?;
            assembler.code.mov(r14, rsi)?;
        }
    }

    jit_mir::emit(function, allocation, &mut assembler)
        .map_err(|error| AssemblyError(error.to_string()))?;

    assembler.flush()?;

    let epilogue = assembler.length;

    if frame != 0 {
        assembler.code.add(rsp, frame)?;
    }

    for &register in saved.iter().rev() {
        assembler.code.pop(register)?;
    }

    assembler.code.ret()?;
    assembler.flush()?;

    let mut bytes = assembler.encoder.take_buffer();

    for fixup in assembler.fixups {
        let relative = (epilogue - (fixup + 4)) as i32;
        bytes[fixup..fixup + 4].copy_from_slice(&relative.to_le_bytes());
    }

    Ok(bytes)
}

impl Assembler<'_> {
    fn flush(&mut self) -> Result<(), AssemblyError> {
        for instruction in self.code.instructions() {
            self.length += self.encoder.encode(instruction, self.length as u64)?;
        }

        self.code.reset();

        Ok(())
    }

    fn jump_to_epilogue(&mut self, code: Code) -> Result<(), AssemblyError> {
        self.flush()?;

        let jump = iced_x86::Instruction::with_branch(code, 0)?;

        self.length += self.encoder.encode(&jump, self.length as u64)?;
        self.fixups.push(self.length - 4);

        Ok(())
    }

    fn register(&self, register: PhysicalRegister) -> Result<usize, AssemblyError> {
        if !ALLOCATABLE_REGISTERS.contains(&register) {
            return Err(AssemblyError(
                "reserved or unsupported physical register".into(),
            ));
        }

        Ok(usize::from(register.number()))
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

    fn constant(&mut self, destination: usize, value: u64) -> Result<(), AssemblyError> {
        if let Ok(value) = u32::try_from(value) {
            self.code.mov(GPR32[destination], value)?;
        } else if let Ok(value) = i32::try_from(value as i64) {
            self.code.add_instruction(iced_x86::Instruction::with2(
                Code::Mov_rm64_imm32,
                iced_x86::Register::from(GPR64[destination]),
                value,
            )?)?;
        } else {
            self.code.mov(GPR64[destination], value)?;
        }

        Ok(())
    }

    fn compare(
        &mut self,
        comparison: &Comparison,
        registers: &[PhysicalRegister],
    ) -> Result<(), AssemblyError> {
        let left = usize::from(registers[0].number());

        sized!(comparison.bits, "unsupported comparison width", |gpr| {
            match comparison.right {
                Source::Immediate(0) => self.code.test(gpr[left], gpr[left])?,
                Source::Immediate(immediate) => self.code.cmp(gpr[left], immediate)?,
                Source::Register(_) => {
                    let right = usize::from(registers[1].number());

                    self.code.cmp(gpr[left], gpr[right])?;
                }
            }
        });

        Ok(())
    }

    fn memory_access(
        &mut self,
        size: u32,
        convention: CallingConvention,
        callback: usize,
    ) -> Result<(), AssemblyError> {
        self.check_convention(convention)?;

        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(AssemblyError("invalid memory access size".into()));
        }

        match self.memory_access {
            Some(MemoryAccess::Callbacks(_)) => {
                let user = offset_of!(MemoryAccessCallbacks, user_context) as i32;
                let first = usize::from(convention.argument_register(0).unwrap().number());
                let third = usize::from(convention.argument_register(2).unwrap().number());

                self.code.mov(GPR64[first], qword_ptr(r14 + user))?;
                self.code.mov(GPR32[third], size)?;
                self.code.call(qword_ptr(r14 + callback as i32))?;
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
        self.remaining -= 1;

        let register = |index: usize| usize::from(registers[index].number());

        match *instruction {
            Instruction::Constant { bits, value, .. } => {
                if !matches!(bits, 32 | 64) {
                    return Err(AssemblyError("unsupported constant width".into()));
                }

                self.constant(register(0), value)?;
            }
            Instruction::ContextAddress { .. } => {
                self.code.mov(GPR64[register(0)], r15)?;
            }
            Instruction::LoadContext { bits, offset, .. } => {
                let destination = register(0);

                match bits {
                    8 => self
                        .code
                        .movzx(GPR32[destination], byte_ptr(r15 + offset))?,
                    32 => self.code.mov(GPR32[destination], dword_ptr(r15 + offset))?,
                    64 => self.code.mov(GPR64[destination], qword_ptr(r15 + offset))?,
                    _ => return Err(AssemblyError("unsupported context load width".into())),
                }
            }
            Instruction::StoreContext { bits, offset, .. } => {
                let source = register(0);

                match bits {
                    8 => self.code.mov(byte_ptr(r15 + offset), GPR8[source])?,
                    32 => self.code.mov(dword_ptr(r15 + offset), GPR32[source])?,
                    64 => self.code.mov(qword_ptr(r15 + offset), GPR64[source])?,
                    _ => return Err(AssemblyError("unsupported context store width".into())),
                }
            }
            Instruction::Binary {
                operation,
                bits,
                right: Source::Immediate(immediate),
                ..
            } => {
                let destination = register(registers.len() - 1);

                sized!(bits, "unsupported arithmetic width", |gpr| {
                    let destination = gpr[destination];

                    match operation {
                        BinaryOperation::Add => self.code.add(destination, immediate)?,
                        BinaryOperation::Subtract => self.code.sub(destination, immediate)?,
                        BinaryOperation::And => self.code.and(destination, immediate)?,
                        BinaryOperation::Or => self.code.or(destination, immediate)?,
                        BinaryOperation::Xor => self.code.xor(destination, immediate)?,
                    }
                });
            }
            Instruction::Binary {
                operation, bits, ..
            } => {
                let right = register(1);
                let destination = register(registers.len() - 1);

                sized!(bits, "unsupported arithmetic width", |gpr| {
                    let (destination, right) = (gpr[destination], gpr[right]);

                    match operation {
                        BinaryOperation::Add => self.code.add(destination, right)?,
                        BinaryOperation::Subtract => self.code.sub(destination, right)?,
                        BinaryOperation::And => self.code.and(destination, right)?,
                        BinaryOperation::Or => self.code.or(destination, right)?,
                        BinaryOperation::Xor => self.code.xor(destination, right)?,
                    }
                });
            }
            Instruction::Compare { comparison, .. } => {
                self.compare(&comparison, registers)?;

                let destination = register(registers.len() - 1);

                match comparison.condition {
                    Condition::Eq => self.code.sete(GPR8[destination])?,
                    Condition::Ne => self.code.setne(GPR8[destination])?,
                    Condition::Ult => self.code.setb(GPR8[destination])?,
                    Condition::Ule => self.code.setbe(GPR8[destination])?,
                    Condition::Ugt => self.code.seta(GPR8[destination])?,
                    Condition::Uge => self.code.setae(GPR8[destination])?,
                    Condition::Slt => self.code.setl(GPR8[destination])?,
                    Condition::Sle => self.code.setle(GPR8[destination])?,
                    Condition::Sgt => self.code.setg(GPR8[destination])?,
                    Condition::Sge => self.code.setge(GPR8[destination])?,
                }

                self.code.movzx(GPR32[destination], GPR8[destination])?;
            }
            Instruction::Select {
                bits, condition, ..
            } => {
                self.compare(&condition, registers)?;

                let on_true = register(registers.len() - 3);
                let destination = register(registers.len() - 1);

                sized!(bits, "unsupported select width", |gpr| {
                    let (destination, on_true) = (gpr[destination], gpr[on_true]);

                    match condition.condition {
                        Condition::Eq => self.code.cmove(destination, on_true)?,
                        Condition::Ne => self.code.cmovne(destination, on_true)?,
                        Condition::Ult => self.code.cmovb(destination, on_true)?,
                        Condition::Ule => self.code.cmovbe(destination, on_true)?,
                        Condition::Ugt => self.code.cmova(destination, on_true)?,
                        Condition::Uge => self.code.cmovae(destination, on_true)?,
                        Condition::Slt => self.code.cmovl(destination, on_true)?,
                        Condition::Sle => self.code.cmovle(destination, on_true)?,
                        Condition::Sgt => self.code.cmovg(destination, on_true)?,
                        Condition::Sge => self.code.cmovge(destination, on_true)?,
                    }
                });
            }
            Instruction::LoadMemory {
                size,
                bits,
                convention,
                ..
            } => {
                if !matches!(bits, 32 | 64) || size * 8 > bits {
                    return Err(AssemblyError("invalid memory load width".into()));
                }

                self.memory_access(size, convention, offset_of!(MemoryAccessCallbacks, read))?;
            }
            Instruction::StoreMemory {
                size, convention, ..
            } => self.memory_access(size, convention, offset_of!(MemoryAccessCallbacks, write))?,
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

                self.constant(11, address as u64)?;
                self.code.call(r11)?;

                if return_bits == 32 {
                    self.code.mov(eax, eax)?;
                }
            }
            Instruction::ReturnIf { condition } => {
                self.compare(&condition, registers)?;

                self.jump_to_epilogue(match condition.condition {
                    Condition::Eq => Code::Je_rel32_64,
                    Condition::Ne => Code::Jne_rel32_64,
                    Condition::Ult => Code::Jb_rel32_64,
                    Condition::Ule => Code::Jbe_rel32_64,
                    Condition::Ugt => Code::Ja_rel32_64,
                    Condition::Uge => Code::Jae_rel32_64,
                    Condition::Slt => Code::Jl_rel32_64,
                    Condition::Sle => Code::Jle_rel32_64,
                    Condition::Sgt => Code::Jg_rel32_64,
                    Condition::Sge => Code::Jge_rel32_64,
                })?;
            }
            Instruction::Return => {
                if self.remaining != 0 {
                    self.jump_to_epilogue(Code::Jmp_rel32_64)?;
                }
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

        self.code.mov(GPR64[to], GPR64[from])?;

        Ok(())
    }

    fn emit_spill(&mut self, from: PhysicalRegister, slot: u32) -> Result<(), AssemblyError> {
        let from = self.register(from)?;
        let offset = self.spill_offset(slot)?;

        self.code.mov(qword_ptr(rsp + offset), GPR64[from])?;

        Ok(())
    }

    fn emit_reload(&mut self, slot: u32, to: PhysicalRegister) -> Result<(), AssemblyError> {
        let to = self.register(to)?;
        let offset = self.spill_offset(slot)?;

        self.code.mov(GPR64[to], qword_ptr(rsp + offset))?;

        Ok(())
    }
}
