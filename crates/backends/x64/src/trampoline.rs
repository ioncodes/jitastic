use std::collections::HashSet;

use iced_x86::code_asm::*;
use jit_gir::Endian;
use jit_mir::{PhysicalRegister, RegisterClass};
use jit_rt::MemoryAccessCallbacks;

use crate::emit::{GPR64, XMM};
use crate::link;
use crate::{AssemblyError, CallingConvention, PatchKind, PatchSite, PinnedField};

const SAVED_REGISTERS: [AsmRegister64; 10] = [rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11, r15];
const FLAGS_OFFSET: i32 = SAVED_REGISTERS.len() as i32 * 8;

enum Location {
    Register(AsmRegister64),
    Stack(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Trampoline {
    pub kind: PatchKind,
    pub size: u32,
    pub address_register: PhysicalRegister,
}

pub struct TrampolineInstance {
    pub trampoline: Trampoline,
    pub address: *const u8,
}

impl Trampoline {
    pub fn generate(
        &self,
        endian: Endian,
        callbacks: &MemoryAccessCallbacks,
        guest_context: u8,
        fields: &[PinnedField],
    ) -> Result<Vec<u8>, AssemblyError> {
        let (context, address, size, value, shadow) = match CallingConvention::native() {
            CallingConvention::Windows => (rcx, rdx, r8d, r9, 32),
            CallingConvention::SystemV => (rdi, rsi, edx, rcx, 0),
        };
        let mut code = CodeAssembler::new(64)?;

        for field in fields {
            link::store_field(&mut code, guest_context, field)?;
        }

        emit_trampoline_prologue(&mut code)?;

        if shadow != 0 {
            code.sub(rsp, shadow)?;
        }

        code.mov(context, callbacks.user_context as u64)?;
        load_register(
            &mut code,
            address,
            register_location(self.address_register)?,
        )?;
        code.mov(size, self.size)?;

        match self.kind {
            PatchKind::Store { source } => {
                load_register(&mut code, rax, register_location(source)?)?;
                convert_value_to_host_format(&mut code, self.size, endian)?;
                code.mov(value, rax)?;
                code.mov(r11, callbacks.write as usize as u64)?;
                code.call(r11)?;
            }
            PatchKind::Load { .. } | PatchKind::Compare => {
                code.mov(r11, callbacks.read as usize as u64)?;
                code.call(r11)?;
                convert_value_to_host_format(&mut code, self.size, endian)?;
            }
        }

        match self.kind {
            PatchKind::Load { destination } => {
                store_register(&mut code, register_location(destination)?, rax)?;
            }
            PatchKind::Compare => {
                code.push(qword_ptr(r15 + FLAGS_OFFSET))?;
                code.popfq()?;
                match self.size {
                    1 => code.cmp(al, 0i32)?,
                    2 => code.cmp(ax, 0i32)?,
                    4 => code.cmp(eax, 0i32)?,
                    8 => code.cmp(rax, 0i32)?,
                    _ => return Err(AssemblyError("invalid memory access size".into())),
                }
                code.pushfq()?;
                code.pop(qword_ptr(r15 + FLAGS_OFFSET))?;
            }
            PatchKind::Store { .. } => {}
        }

        emit_trampoline_epilogue(&mut code, guest_context, fields)?;

        Ok(code.assemble(0)?)
    }
}

fn emit_trampoline_prologue(code: &mut CodeAssembler) -> Result<(), AssemblyError> {
    code.pushfq()?;
    for register in SAVED_REGISTERS {
        save_register(code, register)?;
    }

    code.mov(r15, rsp)?;
    code.sub(rsp, (XMM.len() * 16) as i32)?;

    for (index, register) in XMM.into_iter().enumerate() {
        let offset = -((index + 1) as i32 * 16);
        code.movdqu(xmmword_ptr(r15 + offset), register)?;
    }

    code.and(rsp, -16i32)?;

    Ok(())
}

fn emit_trampoline_epilogue(
    code: &mut CodeAssembler,
    guest_context: u8,
    fields: &[PinnedField],
) -> Result<(), AssemblyError> {
    for (index, register) in XMM.into_iter().enumerate() {
        let offset = -((index + 1) as i32 * 16);
        code.movdqu(register, xmmword_ptr(r15 + offset))?;
    }

    code.mov(rsp, r15)?;
    for register in SAVED_REGISTERS.into_iter().rev() {
        restore_register(code, register)?;
    }

    code.popfq()?;

    for field in fields {
        link::load_field(code, guest_context, field)?;
    }

    code.ret()?;

    Ok(())
}

fn save_register(code: &mut CodeAssembler, register: AsmRegister64) -> Result<(), AssemblyError> {
    code.push(register).map_err(AssemblyError::from)
}

fn restore_register(
    code: &mut CodeAssembler,
    register: AsmRegister64,
) -> Result<(), AssemblyError> {
    code.pop(register).map_err(AssemblyError::from)
}

fn register_location(register: PhysicalRegister) -> Result<Location, AssemblyError> {
    match (register.class(), GPR64.get(usize::from(register.number()))) {
        (RegisterClass::Integer, Some(&host)) if host != rsp => {
            match SAVED_REGISTERS.iter().position(|&saved| saved == host) {
                Some(index) => Ok(Location::Stack(
                    (SAVED_REGISTERS.len() - 1 - index) as i32 * 8,
                )),
                None => Ok(Location::Register(host)),
            }
        }
        _ => Err(AssemblyError("unsupported trampoline register".into())),
    }
}

fn load_register(
    code: &mut CodeAssembler,
    destination: AsmRegister64,
    source: Location,
) -> Result<(), AssemblyError> {
    match source {
        Location::Register(register) => code.mov(destination, register),
        Location::Stack(offset) => code.mov(destination, qword_ptr(r15 + offset)),
    }
    .map_err(AssemblyError::from)
}

fn store_register(
    code: &mut CodeAssembler,
    destination: Location,
    source: AsmRegister64,
) -> Result<(), AssemblyError> {
    match destination {
        Location::Register(register) => code.mov(register, source),
        Location::Stack(offset) => code.mov(qword_ptr(r15 + offset), source),
    }
    .map_err(AssemblyError::from)
}

fn convert_value_to_host_format(
    code: &mut CodeAssembler,
    size: u32,
    endian: Endian,
) -> Result<(), AssemblyError> {
    match size {
        1 => code.movzx(eax, al)?,
        2 => {
            code.movzx(eax, ax)?;
            if endian == Endian::Big {
                code.rol(ax, 8i32)?;
            }
        }
        4 => {
            code.mov(eax, eax)?;
            if endian == Endian::Big {
                code.bswap(eax)?;
            }
        }
        8 => {
            if endian == Endian::Big {
                code.bswap(rax)?;
            }
        }
        _ => return Err(AssemblyError("invalid memory access size".into())),
    }

    Ok(())
}

impl From<&PatchSite> for Trampoline {
    fn from(site: &PatchSite) -> Self {
        Self {
            kind: site.kind,
            size: site.size,
            address_register: site.address_register,
        }
    }
}

pub fn collect_trampolines(sites: &[PatchSite]) -> HashSet<Trampoline> {
    sites.iter().map(Trampoline::from).collect()
}
