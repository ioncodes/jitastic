use std::collections::HashSet;

use jit_gir::Endian;
use jit_mir::{PhysicalRegister, RegisterClass};
use jit_rt::MemoryAccessCallbacks;

use crate::asm::{self, NZCV, Ops, asm};
use crate::emit::SCRATCH;
use crate::link;
use crate::{AssemblyError, PatchKind, PatchSite, PinnedField};

const SAVED_INTEGERS: u8 = 18;
const LR_OFFSET: u32 = SAVED_INTEGERS as u32 * 8;
const FLAGS_OFFSET: u32 = LR_OFFSET + 8;
const VECTOR_BASE: u32 = FLAGS_OFFSET + 8;
const SAVED_VECTORS: [u8; 24] = [
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
];
const FRAME: u32 = VECTOR_BASE + SAVED_VECTORS.len() as u32 * 16;

const _: () = assert!(FRAME.is_multiple_of(16) && VECTOR_BASE.is_multiple_of(16) && FRAME < 4096);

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

fn saved_number(register: PhysicalRegister) -> Result<u8, AssemblyError> {
    if register.class() != RegisterClass::Integer || register.number() >= 31 {
        return Err(AssemblyError("unsupported trampoline register".into()));
    }

    Ok(register.number())
}

fn load_saved(
    ops: &mut Ops,
    destination: u8,
    register: PhysicalRegister,
) -> Result<(), AssemblyError> {
    if register == PhysicalRegister::integer(asm::ZR) {
        asm!(ops; mov X(destination), xzr);
        return Ok(());
    }

    let number = saved_number(register)?;

    if number < SAVED_INTEGERS {
        asm!(ops; ldr X(destination), [sp, #u32::from(number) * 8]);
    } else {
        asm!(ops; mov X(destination), X(number));
    }

    Ok(())
}

fn store_saved(ops: &mut Ops, register: PhysicalRegister, value: u8) -> Result<(), AssemblyError> {
    let number = saved_number(register)?;

    if number < SAVED_INTEGERS {
        asm!(ops; str X(value), [sp, #u32::from(number) * 8]);
    } else {
        asm!(ops; mov X(number), X(value));
    }

    Ok(())
}

fn convert(ops: &mut Ops, register: u8, size: u32, endian: Endian) -> Result<(), AssemblyError> {
    let swap = endian == Endian::Big;

    match (size, swap) {
        (1, _) => asm!(ops; uxtb W(register), W(register)),
        (2, true) => asm!(ops
            ; rev16 W(register), W(register)
            ; uxth W(register), W(register)
        ),
        (2, false) => asm!(ops; uxth W(register), W(register)),
        (4, true) => asm!(ops; rev W(register), W(register)),
        (4, false) => asm!(ops; mov W(register), W(register)),
        (8, true) => asm!(ops; rev X(register), X(register)),
        (8, false) => {}
        _ => return Err(AssemblyError("invalid memory access size".into())),
    }

    Ok(())
}

impl Trampoline {
    pub fn generate(
        &self,
        endian: Endian,
        callbacks: &MemoryAccessCallbacks,
        context: u8,
        fields: &[PinnedField],
    ) -> Result<Vec<u8>, AssemblyError> {
        let mut ops = asm::new_ops();

        asm!(ops; sub sp, sp, #FRAME);

        for number in (0..SAVED_INTEGERS).step_by(2) {
            asm!(ops; stp X(number), X(number + 1), [sp, #i32::from(number) * 8]);
        }

        asm!(ops
            ; str x30, [sp, #LR_OFFSET]
            ; mrs X(SCRATCH), #NZCV
            ; str X(SCRATCH), [sp, #FLAGS_OFFSET]
        );

        for (index, pair) in SAVED_VECTORS.chunks(2).enumerate() {
            let offset = VECTOR_BASE + index as u32 * 32;
            asm!(ops; stp Q(pair[0]), Q(pair[1]), [sp, #offset as i32]);
        }

        for field in fields {
            link::store_field(&mut ops, context, field)?;
        }

        load_saved(&mut ops, 1, self.address_register)?;
        asm!(ops; movz w2, #self.size);

        match self.kind {
            PatchKind::Store { source } => {
                load_saved(&mut ops, 3, source)?;
                convert(&mut ops, 3, self.size, endian)?;
                asm::mov_imm(&mut ops, true, 0, callbacks.user_context as u64);
                asm::mov_imm(&mut ops, true, SCRATCH, callbacks.write as usize as u64);
                asm!(ops; blr X(SCRATCH));
            }
            PatchKind::Load { destination } => {
                asm::mov_imm(&mut ops, true, 0, callbacks.user_context as u64);
                asm::mov_imm(&mut ops, true, SCRATCH, callbacks.read as usize as u64);
                asm!(ops; blr X(SCRATCH));
                convert(&mut ops, 0, self.size, endian)?;
                store_saved(&mut ops, destination, 0)?;
            }
            PatchKind::Compare => {
                return Err(AssemblyError(
                    "memory comparisons are not fused on arm64".into(),
                ));
            }
        }

        for field in fields {
            link::load_field(&mut ops, context, field)?;
        }

        for (index, pair) in SAVED_VECTORS.chunks(2).enumerate() {
            let offset = VECTOR_BASE + index as u32 * 32;
            asm!(ops; ldp Q(pair[0]), Q(pair[1]), [sp, #offset as i32]);
        }

        asm!(ops
            ; ldr X(SCRATCH), [sp, #FLAGS_OFFSET]
            ; msr NZCV, X(SCRATCH)
            ; ldr x30, [sp, #LR_OFFSET]
        );

        for number in (0..SAVED_INTEGERS).step_by(2) {
            asm!(ops; ldp X(number), X(number + 1), [sp, #i32::from(number) * 8]);
        }

        asm!(ops
            ; add sp, sp, #FRAME
            ; ret
        );

        asm::finalize(ops).map_err(AssemblyError)
    }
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
