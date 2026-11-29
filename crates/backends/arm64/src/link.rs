use std::mem::offset_of;

use jit_backend::link::{CONTINUE, EXIT, Registers, RunContext};
use jit_backend::{AssemblyError, LinkedFeature, Operation, PinnedField};
use jit_mir::PhysicalRegister;

use crate::Arm64;
use crate::asm::{self, Ops, asm};
use crate::emit::{SCRATCH, SCRATCH2};

pub(crate) const CONTEXT: u8 = 19;
pub(crate) const MEMORY: u8 = 20;
pub(crate) const RUN: u8 = 21;

pub(crate) const PINNED_REGISTERS: [PhysicalRegister; 2] =
    [PhysicalRegister::integer(22), PhysicalRegister::integer(23)];

pub(crate) const FRAME_SIZE: u32 = 4096;

fn require_linked(registers: &Registers<Arm64>) -> Result<(), AssemblyError> {
    match registers.stubs() {
        Some(()) => Ok(()),
        None => Err(AssemblyError::RequiresLinking(LinkedFeature::ExitStubs)),
    }
}

pub(crate) fn exit_stub(
    registers: &Registers<Arm64>,
    ops: &mut Ops,
    next: Option<u64>,
) -> Result<(), AssemblyError> {
    require_linked(registers)?;

    let status = offset_of!(RunContext, status) as u32;
    let exit = offset_of!(RunContext, exit) as u32;
    let next_offset = offset_of!(RunContext, next) as u32;

    match next {
        Some(next) => {
            let literal = asm::label(ops);
            asm!(ops
                ; ldr X(SCRATCH), =>literal
                ; str X(SCRATCH), [X(RUN), #next_offset]
                ; movz X(SCRATCH), #CONTINUE as u32
                ; str X(SCRATCH), [X(RUN), #status]
                ; ldr X(SCRATCH), [X(RUN), #exit]
                ; br X(SCRATCH)
                ; =>literal
                ; .u64 next
            );
        }
        None => {
            asm!(ops
                ; str xzr, [X(RUN), #status]
                ; ldr X(SCRATCH), [X(RUN), #exit]
                ; br X(SCRATCH)
            );
        }
    }

    Ok(())
}

pub(crate) fn continue_with_scratch(
    registers: &Registers<Arm64>,
    ops: &mut Ops,
) -> Result<(), AssemblyError> {
    require_linked(registers)?;

    let status = offset_of!(RunContext, status) as u32;
    let exit = offset_of!(RunContext, exit) as u32;
    let next_offset = offset_of!(RunContext, next) as u32;

    asm!(ops
        ; str X(SCRATCH), [X(RUN), #next_offset]
        ; movz X(SCRATCH), #CONTINUE as u32
        ; str X(SCRATCH), [X(RUN), #status]
        ; ldr X(SCRATCH), [X(RUN), #exit]
        ; br X(SCRATCH)
    );

    Ok(())
}

const _: () = assert!(EXIT == 0, "the exit stub stores xzr as the exit status");

pub(crate) fn trampoline(registers: &Registers<Arm64>) -> Result<(Vec<u8>, usize), AssemblyError> {
    let mut ops = asm::new_ops();
    let (context, memory, run) = (CONTEXT, MEMORY, RUN);

    asm!(ops
        ; stp x29, x30, [sp, -16]!
        ; mov x29, sp
        ; stp x19, x20, [sp, -16]!
        ; stp x21, x22, [sp, -16]!
        ; stp x23, x24, [sp, -16]!
        ; stp x25, x26, [sp, -16]!
        ; stp x27, x28, [sp, -16]!
        ; sub sp, sp, #FRAME_SIZE >> 12, lsl 12
        ; mov X(context), x0
        ; mov X(memory), x1
        ; mov X(run), x2
    );

    for field in &registers.fields {
        load_field(&mut ops, context, field)?;
    }

    asm!(ops; br x3);

    let exit = asm::offset(&ops);

    for field in &registers.fields {
        store_field(&mut ops, context, field)?;
    }

    asm!(ops
        ; add sp, sp, #FRAME_SIZE >> 12, lsl 12
        ; ldp x27, x28, [sp], 16
        ; ldp x25, x26, [sp], 16
        ; ldp x23, x24, [sp], 16
        ; ldp x21, x22, [sp], 16
        ; ldp x19, x20, [sp], 16
        ; ldp x29, x30, [sp], 16
        ; ret
    );

    let code = asm::finalize(ops)?;

    Ok((code, exit))
}

const _: () = assert!(FRAME_SIZE.is_multiple_of(4096) && FRAME_SIZE >> 12 < 4096);

pub(crate) fn access(
    ops: &mut Ops,
    load: bool,
    size: u32,
    register: u8,
    base: u8,
    offset: i64,
    float: bool,
) {
    let encoded = if float {
        asm::ldst_fp(ops, load, size, register, base, offset)
    } else {
        asm::ldst(ops, load, size, register, base, offset)
    };

    if encoded {
        return;
    }

    let scratch = if !float && load && register != base {
        register
    } else {
        SCRATCH2
    };

    asm::mov_imm(ops, true, scratch, offset as u64);
    asm!(ops; add X(scratch), X(base), X(scratch));

    if float {
        asm::ldst_fp(ops, load, size, register, scratch, 0);
    } else {
        asm::ldst(ops, load, size, register, scratch, 0);
    }
}

fn field_size(field: &PinnedField) -> Result<u32, AssemblyError> {
    match field.slot.bits {
        32 => Ok(4),
        64 => Ok(8),
        _ => Err(AssemblyError::UnsupportedWidth(Operation::PinnedField)),
    }
}

pub(crate) fn load_field(
    ops: &mut Ops,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    access_field(ops, true, context, field)
}

pub(crate) fn store_field(
    ops: &mut Ops,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    access_field(ops, false, context, field)
}

fn access_field(
    ops: &mut Ops,
    load: bool,
    context: u8,
    field: &PinnedField,
) -> Result<(), AssemblyError> {
    let size = field_size(field)?;
    let offset = i64::from(field.slot.offset);

    access(
        ops,
        load,
        size,
        field.register.number(),
        context,
        offset,
        false,
    );

    Ok(())
}
