use std::mem::offset_of;

use iced_x86::code_asm::*;
use jit_backend::link::{CONTINUE, EXIT, Registers, RunContext};
use jit_backend::{AssemblyError, LinkedFeature, Operation, PinnedField};
use jit_mir::PhysicalRegister;

use crate::X64;
use crate::emit::{Error, GPR32, GPR64, XMM};
use crate::instruction::CallingConvention;

pub(crate) const CONTEXT: u8 = 15;
pub(crate) const MEMORY: u8 = 14;
pub(crate) const RUN: u8 = 13;

/// The scratch register that fault stubs of linked code may clobber.
pub(crate) const STUB_SCRATCH: u8 = 12;

const CALLEE_SAVED_XMM: usize = 6;

pub(crate) const LINK_REGISTERS: [PhysicalRegister; 26] = [
    PhysicalRegister::float(0),
    PhysicalRegister::float(1),
    PhysicalRegister::float(2),
    PhysicalRegister::float(3),
    PhysicalRegister::float(4),
    PhysicalRegister::float(5),
    PhysicalRegister::float(6),
    PhysicalRegister::float(7),
    PhysicalRegister::float(8),
    PhysicalRegister::float(9),
    PhysicalRegister::float(10),
    PhysicalRegister::float(11),
    PhysicalRegister::float(12),
    PhysicalRegister::float(13),
    PhysicalRegister::float(14),
    PhysicalRegister::float(15),
    PhysicalRegister::integer(0),
    PhysicalRegister::integer(1),
    PhysicalRegister::integer(2),
    PhysicalRegister::integer(8),
    PhysicalRegister::integer(9),
    PhysicalRegister::integer(10),
    PhysicalRegister::integer(6),
    PhysicalRegister::integer(7),
    PhysicalRegister::integer(5),
    PhysicalRegister::integer(3),
];

pub(crate) const PINNED_REGISTERS: [PhysicalRegister; 2] =
    [PhysicalRegister::integer(3), PhysicalRegister::integer(5)];

const _: () = {
    let mut index = 0;

    while index < LINK_REGISTERS.len() {
        assert!(
            !matches!(
                LINK_REGISTERS[index].class(),
                jit_mir::RegisterClass::Integer
            ) || LINK_REGISTERS[index].number() != STUB_SCRATCH,
            "linked code must not allocate the stub scratch register"
        );
        index += 1;
    }
};

const SUCCESSOR_PLACEHOLDER: u64 = 0x6969_6767_6969_6767;

pub(crate) const FRAME_SIZE: i32 = 4088;

/// The precomputed exit stubs that linked blocks append.
pub struct ExitStubs {
    exit: Vec<u8>,
    successor: Vec<u8>,
    successor_target: usize,
}

pub(crate) fn exit_stub(
    registers: &Registers<X64>,
    bytes: &mut Vec<u8>,
    next: Option<u64>,
) -> Result<(), Error> {
    let Some(stubs) = registers.stubs() else {
        return Err(Error(AssemblyError::RequiresLinking(
            LinkedFeature::ExitStubs,
        )));
    };

    match next {
        Some(next) => {
            let target = bytes.len() + stubs.successor_target;

            bytes.extend_from_slice(&stubs.successor);
            bytes[target..target + 8].copy_from_slice(&next.to_le_bytes());
        }
        None => bytes.extend_from_slice(&stubs.exit),
    }

    Ok(())
}

impl ExitStubs {
    pub(crate) fn new() -> Result<Self, Error> {
        let run = GPR64[usize::from(RUN)];
        let status = offset_of!(RunContext, status) as i32;
        let exit = offset_of!(RunContext, exit) as i32;
        let next = offset_of!(RunContext, next) as i32;

        let mut code = CodeAssembler::new(64)?;

        code.mov(qword_ptr(run + status), EXIT as i32)?;
        code.jmp(qword_ptr(run + exit))?;

        let exit_stub = code.assemble(0)?;

        code.reset();
        code.mov(r11, SUCCESSOR_PLACEHOLDER)?;
        code.mov(qword_ptr(run + next), r11)?;
        code.mov(qword_ptr(run + status), CONTINUE as i32)?;
        code.jmp(qword_ptr(run + exit))?;

        let successor = code.assemble(0)?;
        let placeholder = SUCCESSOR_PLACEHOLDER.to_le_bytes();
        let successor_target = successor
            .windows(8)
            .position(|window| window == placeholder)
            .ok_or(Error(AssemblyError::SuccessorStub))?;

        Ok(Self {
            exit: exit_stub,
            successor,
            successor_target,
        })
    }
}

pub(crate) fn trampoline(registers: &Registers<X64>) -> Result<(Vec<u8>, usize), Error> {
    let context = GPR64[usize::from(CONTEXT)];
    let memory = GPR64[usize::from(MEMORY)];
    let run = GPR64[usize::from(RUN)];

    let (saved, saved_xmm, arguments): (&[AsmRegister64], &[AsmRegisterXmm], [AsmRegister64; 4]) =
        match CallingConvention::NATIVE {
            CallingConvention::Windows => (
                &[rbx, rbp, rsi, rdi, r12, r13, r14, r15],
                &XMM[CALLEE_SAVED_XMM..],
                [rcx, rdx, r8, r9],
            ),
            CallingConvention::SystemV => {
                (&[rbx, rbp, r12, r13, r14, r15], &[], [rdi, rsi, rdx, rcx])
            }
        };
    let xmm_bytes = (saved_xmm.len() * 16) as i32;

    let mut code = CodeAssembler::new(64)?;

    for &register in saved {
        code.push(register)?;
    }

    if xmm_bytes != 0 {
        code.sub(rsp, xmm_bytes)?;

        for (index, &register) in saved_xmm.iter().enumerate() {
            code.movdqu(xmmword_ptr(rsp + index as i32 * 16), register)?;
        }
    }

    code.sub(rsp, FRAME_SIZE)?;
    code.test(byte_ptr(rsp), 0)?;
    code.mov(r11, arguments[3])?;
    code.mov(context, arguments[0])?;
    code.mov(memory, arguments[1])?;
    code.mov(run, arguments[2])?;

    for field in &registers.fields {
        load_field(&mut code, CONTEXT, field)?;
    }

    code.jmp(r11)?;

    let mut bytes = code.assemble(0)?;
    let exit = bytes.len();

    code.reset();

    for field in &registers.fields {
        store_field(&mut code, CONTEXT, field)?;
    }

    code.add(rsp, FRAME_SIZE)?;

    if xmm_bytes != 0 {
        for (index, &register) in saved_xmm.iter().enumerate() {
            code.movdqu(register, xmmword_ptr(rsp + index as i32 * 16))?;
        }

        code.add(rsp, xmm_bytes)?;
    }

    for &register in saved.iter().rev() {
        code.pop(register)?;
    }

    code.ret()?;
    bytes.extend(code.assemble(0)?);

    Ok((bytes, exit))
}

pub(crate) fn load_field(
    code: &mut CodeAssembler,
    context: u8,
    field: &PinnedField,
) -> Result<(), Error> {
    let context = GPR64[usize::from(context)];
    let register = usize::from(field.register.number());

    match field.slot.bits {
        32 => code.mov(GPR32[register], dword_ptr(context + field.slot.offset))?,
        64 => code.mov(GPR64[register], qword_ptr(context + field.slot.offset))?,
        _ => {
            return Err(Error(AssemblyError::UnsupportedWidth(
                Operation::PinnedField,
            )));
        }
    }

    Ok(())
}

pub(crate) fn store_field(
    code: &mut CodeAssembler,
    context: u8,
    field: &PinnedField,
) -> Result<(), Error> {
    let context = GPR64[usize::from(context)];
    let register = usize::from(field.register.number());

    match field.slot.bits {
        32 => code.mov(dword_ptr(context + field.slot.offset), GPR32[register])?,
        64 => code.mov(qword_ptr(context + field.slot.offset), GPR64[register])?,
        _ => {
            return Err(Error(AssemblyError::UnsupportedWidth(
                Operation::PinnedField,
            )));
        }
    }

    Ok(())
}
