use std::ops::Range;

use iced_x86::BlockEncoderOptions;
use iced_x86::code_asm::*;
use jit_backend::{AssemblyError, Operation, PatchKind, PatchSite};
use jit_mir::PhysicalRegister;
use jit_rt::PageTable;

use crate::emit::{Error, GPR8, GPR16, GPR32, GPR64};

pub(crate) const PATCH_BYTES: usize = 5;

pub(crate) struct StubCode {
    pub bytes: Vec<u8>,
    pub inline: Range<usize>,
}

pub(crate) fn direct_access(
    code: &mut CodeAssembler,
    memory: AsmRegister64,
    size: u32,
    address_register: PhysicalRegister,
    kind: PatchKind,
) -> Result<(), Error> {
    let address = GPR64[usize::from(address_register.number())];

    match kind {
        PatchKind::Load { destination } => {
            let destination = usize::from(destination.number());

            match size {
                1 => code.movzx(GPR32[destination], byte_ptr(memory + address))?,
                2 => code.movzx(GPR32[destination], word_ptr(memory + address))?,
                4 => code.mov(GPR32[destination], dword_ptr(memory + address))?,
                8 => code.mov(GPR64[destination], qword_ptr(memory + address))?,
                _ => return Err(Error(AssemblyError::InvalidSize(Operation::MemoryAccess))),
            }
        }
        PatchKind::Store { source } => {
            let source = usize::from(source.number());

            match size {
                1 => code.mov(byte_ptr(memory + address), GPR8[source])?,
                2 => code.mov(word_ptr(memory + address), GPR16[source])?,
                4 => code.mov(dword_ptr(memory + address), GPR32[source])?,
                8 => code.mov(qword_ptr(memory + address), GPR64[source])?,
                _ => return Err(Error(AssemblyError::InvalidSize(Operation::MemoryAccess))),
            }
        }
        PatchKind::Compare => match size {
            1 => code.cmp(byte_ptr(memory + address), 0)?,
            2 => code.cmp(word_ptr(memory + address), 0)?,
            4 => code.cmp(dword_ptr(memory + address), 0)?,
            8 => code.cmp(qword_ptr(memory + address), 0)?,
            _ => {
                return Err(Error(AssemblyError::InvalidSize(
                    Operation::MemoryComparison,
                )));
            }
        },
    }

    Ok(())
}

pub(crate) fn generate_stub(
    address: *const u8,
    site: &PatchSite,
    trampoline: *const u8,
    continuation: *const u8,
    page_table: PageTable,
    scratch: u8,
    memory: u8,
) -> Result<StubCode, Error> {
    let memory = GPR64[usize::from(memory)];
    let scratch = GPR64[usize::from(scratch)];
    let address_register = GPR64[usize::from(site.address_register.number())];

    let mut probe = CodeAssembler::new(64)?;
    direct_access(
        &mut probe,
        memory,
        site.size,
        site.address_register,
        site.kind,
    )?;
    let access_length = probe.assemble(0)?.len();

    let mut code = CodeAssembler::new(64)?;
    let mut inline = code.create_label();
    let mut resume = code.create_label();
    let mut slow = code.create_label();

    code.mov(scratch, address_register)?;
    code.shr(scratch, page_table.shift as i32)?;
    code.mov(r11, page_table.base as u64)?;
    code.mov(r11, qword_ptr(r11 + scratch * 8))?;
    code.test(r11, r11)?;
    code.jz(slow)?;

    code.set_label(&mut inline)?;
    direct_access(
        &mut code,
        memory,
        site.size,
        site.address_register,
        site.kind,
    )?;

    for _ in access_length..PATCH_BYTES {
        code.nop()?;
    }

    code.set_label(&mut resume)?;
    code.jmp(continuation as u64)?;
    code.set_label(&mut slow)?;
    code.call(trampoline as u64)?;
    code.jmp(continuation as u64)?;

    let result = code.assemble_options(
        address as u64,
        BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
    )?;
    let start = result.label_ip(&inline)? as usize;
    let end = result.label_ip(&resume)? as usize;

    Ok(StubCode {
        bytes: result.inner.code_buffer,
        inline: start..end,
    })
}
