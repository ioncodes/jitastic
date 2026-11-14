use std::fmt;
use std::mem::offset_of;

use iced_x86::code_asm::*;
use iced_x86::{Code, Encoder, IcedError};
use jit_gir::{Condition, FlagCondition};
use jit_mir::{
    Allocation, Edit, Emitter, Location, MachineFunction, PhysicalRegister, RegisterClass,
    RegisterSet, SpillSlot,
};
use jit_rt::MemoryAccessCallbacks;

use crate::link::{
    self, DISPATCH_SLOTS, DispatchEntry, LinkEnvironment, LinkedCode, RETURN_SLOTS, Registers,
    Relocation, ReturnRing, RunContext,
};
use crate::stub::direct_access;
use crate::{
    BinaryOperation, CallingConvention, CarryOperation, Comparison, FlagValue, Instruction,
    PatchKind, PatchSite, PinnedField, Predicate, Source, StateField, StateStore, StoreValue,
};

pub const ALLOCATABLE_REGISTERS: [PhysicalRegister; 18] = [
    PhysicalRegister::float(0),
    PhysicalRegister::float(1),
    PhysicalRegister::float(2),
    PhysicalRegister::float(3),
    PhysicalRegister::float(4),
    PhysicalRegister::float(5),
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

pub type EntryPoint = unsafe extern "C" fn(*mut u8, *mut u8);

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

pub(crate) const XMM: [AsmRegisterXmm; 16] = [
    xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14,
    xmm15,
];

pub(crate) const GPR8: [AsmRegister8; 16] = [
    al, cl, dl, bl, spl, bpl, sil, dil, r8b, r9b, r10b, r11b, r12b, r13b, r14b, r15b,
];

pub(crate) const GPR16: [AsmRegister16; 16] = [
    ax, cx, dx, bx, sp, bp, si, di, r8w, r9w, r10w, r11w, r12w, r13w, r14w, r15w,
];

pub(crate) const GPR32: [AsmRegister32; 16] = [
    eax, ecx, edx, ebx, esp, ebp, esi, edi, r8d, r9d, r10d, r11d, r12d, r13d, r14d, r15d,
];

pub(crate) const GPR64: [AsmRegister64; 16] = [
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

#[derive(Clone, Copy)]
enum StoreSource {
    Location(Location),
    Constant(u64),
}

struct ColdCall {
    address: usize,
    arguments: Vec<Location>,
    destination: Option<PhysicalRegister>,
    return_bits: u32,
    convention: CallingConvention,
    flushed: Vec<PinnedField>,
    reloaded: Vec<PinnedField>,
    resume: usize,
}

enum ColdExit {
    Return,
    Call(ColdCall),
}

struct ColdPath {
    branch: usize,
    stores: Vec<(StateField, StoreSource)>,
    exit: ColdExit,
}

struct Assembler<'a, 'e> {
    code: CodeAssembler,
    encoder: Encoder,
    length: usize,
    fixups: Vec<usize>,
    convention: CallingConvention,
    registers: &'a Registers,
    environment: Option<&'a mut LinkEnvironment<'e>>,
    spill_offsets: Vec<i32>,
    remaining: usize,
    linked: bool,
    edges: Vec<(usize, u64)>,
    patch_sites: Vec<PatchSite>,
    cold: Vec<ColdPath>,
    branches: Vec<(usize, usize)>,
}

pub fn assemble(
    function: &MachineFunction<Instruction>,
    allocation: &Allocation,
    convention: CallingConvention,
) -> Result<Vec<u8>, AssemblyError> {
    let registers = Registers::standalone(Vec::new());
    let code = assemble_inner(function, allocation, convention, &registers, None)?;
    Ok(code.bytes)
}

pub(crate) fn assemble_standalone(
    function: &MachineFunction<Instruction>,
    allocation: &Allocation,
    convention: CallingConvention,
    registers: &Registers,
) -> Result<LinkedCode, AssemblyError> {
    assemble_inner(function, allocation, convention, registers, None)
}

pub(crate) fn assemble_linked(
    function: &MachineFunction<Instruction>,
    allocation: &Allocation,
    convention: CallingConvention,
    registers: &Registers,
    environment: &mut LinkEnvironment<'_>,
) -> Result<LinkedCode, AssemblyError> {
    assemble_inner(
        function,
        allocation,
        convention,
        registers,
        Some(environment),
    )
}

fn assemble_inner(
    function: &MachineFunction<Instruction>,
    allocation: &Allocation,
    convention: CallingConvention,
    registers: &Registers,
    environment: Option<&mut LinkEnvironment<'_>>,
) -> Result<LinkedCode, AssemblyError> {
    let linked = environment.is_some();
    let spill_slots = allocation.spill_slots();

    let mut used: RegisterSet = [registers.context, registers.memory]
        .into_iter()
        .map(PhysicalRegister::integer)
        .collect();

    for field in &registers.fields {
        used.insert(field.register);
    }

    for index in 0..allocation.instruction_count() {
        for &register in allocation.registers(index) {
            if !registers.allocatable.contains(&register) {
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

    let saved: Vec<_> = if !linked {
        let clobbers = convention.clobbers();

        used.iter()
            .filter(|&register| !clobbers.contains(register))
            .map(|register| GPR64[usize::from(register.number())])
            .collect()
    } else {
        Vec::new()
    };

    let spill_base = match convention {
        CallingConvention::Windows => 32,
        CallingConvention::SystemV => 0,
    };

    let mut spill_offsets = Vec::with_capacity(spill_slots.len());
    let mut spill_bytes = 0;

    for class in spill_slots {
        spill_offsets.push((spill_base + spill_bytes) as i32);
        spill_bytes += match class {
            RegisterClass::Integer => 8,
            RegisterClass::Float => 16,
        };
    }

    if linked && spill_base + spill_bytes > link::FRAME_SIZE as usize {
        return Err(AssemblyError(
            "linked spills exceed the shared frame".into(),
        ));
    }

    let pushed = saved.len() * 8;
    let frame = (spill_base + spill_bytes + pushed + 8).next_multiple_of(16) - pushed - 8;

    if !linked && frame >= 4096 {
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
        registers,
        environment,
        spill_offsets,
        remaining: function.instructions.len(),
        linked,
        edges: Vec::new(),
        patch_sites: Vec::new(),
        cold: Vec::new(),
        branches: Vec::new(),
    };

    if !linked {
        for &register in &saved {
            assembler.code.push(register)?;
        }

        if frame != 0 {
            assembler.code.sub(rsp, frame)?;
        }

        let context = GPR64[usize::from(registers.context)];
        let memory = GPR64[usize::from(registers.memory)];

        match convention {
            CallingConvention::Windows => {
                assembler.code.mov(context, rcx)?;
                assembler.code.mov(memory, rdx)?;
            }
            CallingConvention::SystemV => {
                assembler.code.mov(context, rdi)?;
                assembler.code.mov(memory, rsi)?;
            }
        }

        for field in &registers.fields {
            link::load_field(&mut assembler.code, registers.context, field)?;
        }
    }

    jit_mir::emit(function, allocation, &mut assembler)
        .map_err(|error| AssemblyError(error.to_string()))?;

    assembler.emit_cold_paths()?;

    let epilogue = assembler.length;

    if !linked {
        for field in &registers.fields {
            link::store_field(&mut assembler.code, registers.context, field)?;
        }

        if frame != 0 {
            assembler.code.add(rsp, frame)?;
        }

        for &register in saved.iter().rev() {
            assembler.code.pop(register)?;
        }

        assembler.code.ret()?;
        assembler.flush()?;
    }

    let mut bytes = assembler.encoder.take_buffer();
    let returns = matches!(function.instructions.last(), Some(Instruction::Return));

    if linked && (!assembler.fixups.is_empty() || returns) {
        registers.exit_stub(&mut bytes, None)?;
    }

    for fixup in assembler.fixups {
        fix_relative(&mut bytes, fixup, epilogue)?;
    }

    for (displacement, target) in assembler.branches {
        fix_relative(&mut bytes, displacement, target)?;
    }

    let linking = matches!(&assembler.environment, Some(environment) if environment.linking);
    let mut edges = Vec::with_capacity(assembler.edges.len());

    for (displacement, target) in assembler.edges {
        let unresolved = bytes.len();

        registers.exit_stub(&mut bytes, Some(target))?;

        if linking {
            edges.push(Relocation {
                displacement,
                target,
                unresolved,
            });
        }

        fix_relative(&mut bytes, displacement, unresolved)?;
    }

    Ok(LinkedCode {
        bytes,
        edges,
        patch_sites: assembler.patch_sites,
    })
}

fn fix_relative(bytes: &mut [u8], displacement: usize, target: usize) -> Result<(), AssemblyError> {
    let relative = i32::try_from(target as i64 - (displacement as i64 + 4))
        .map_err(|_| AssemblyError("branch exceeds rel32 range".into()))?;

    bytes[displacement..displacement + 4].copy_from_slice(&relative.to_le_bytes());

    Ok(())
}

#[derive(Clone, Copy)]
enum HostCondition {
    Equal,
    NotEqual,
    Below,
    BelowOrEqual,
    Above,
    AboveOrEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Negative,
    NotNegative,
    Overflow,
    NotOverflow,
}

const fn condition_code(condition: Condition) -> HostCondition {
    match condition {
        Condition::Eq => HostCondition::Equal,
        Condition::Ne => HostCondition::NotEqual,
        Condition::Ult => HostCondition::Below,
        Condition::Ule => HostCondition::BelowOrEqual,
        Condition::Ugt => HostCondition::Above,
        Condition::Uge => HostCondition::AboveOrEqual,
        Condition::Slt => HostCondition::Less,
        Condition::Sle => HostCondition::LessOrEqual,
        Condition::Sgt => HostCondition::Greater,
        Condition::Sge => HostCondition::GreaterOrEqual,
    }
}

const fn jump_code(condition: HostCondition) -> Code {
    match condition {
        HostCondition::Equal => Code::Je_rel32_64,
        HostCondition::NotEqual => Code::Jne_rel32_64,
        HostCondition::Below => Code::Jb_rel32_64,
        HostCondition::BelowOrEqual => Code::Jbe_rel32_64,
        HostCondition::Above => Code::Ja_rel32_64,
        HostCondition::AboveOrEqual => Code::Jae_rel32_64,
        HostCondition::Less => Code::Jl_rel32_64,
        HostCondition::LessOrEqual => Code::Jle_rel32_64,
        HostCondition::Greater => Code::Jg_rel32_64,
        HostCondition::GreaterOrEqual => Code::Jge_rel32_64,
        HostCondition::Negative => Code::Js_rel32_64,
        HostCondition::NotNegative => Code::Jns_rel32_64,
        HostCondition::Overflow => Code::Jo_rel32_64,
        HostCondition::NotOverflow => Code::Jno_rel32_64,
    }
}

impl Assembler<'_, '_> {
    fn flush(&mut self) -> Result<(), AssemblyError> {
        for instruction in self.code.instructions() {
            self.length += self.encoder.encode(instruction, self.length as u64)?;
        }

        self.code.reset();

        Ok(())
    }

    fn append(&mut self, code: &mut CodeAssembler) -> Result<(), AssemblyError> {
        self.flush()?;

        let bytes = code.assemble(self.length as u64)?;

        for &byte in &bytes {
            self.encoder.write_u8(byte);
        }

        self.length += bytes.len();

        Ok(())
    }

    fn scratches(&self, target: usize) -> Result<[AsmRegister64; 2], AssemblyError> {
        let mut scratches = Vec::with_capacity(2);

        for register in &self.registers.allocatable {
            let number = usize::from(register.number());

            if register.class() == RegisterClass::Integer && number != target && scratches.len() < 2
            {
                scratches.push(GPR64[number]);
            }
        }

        scratches
            .try_into()
            .map_err(|_| AssemblyError("not enough scratch registers for an indirect jump".into()))
    }

    fn jump_indirect(&mut self, target: usize, bits: u32, ring: bool) -> Result<(), AssemblyError> {
        let Some(environment) = self.environment.as_deref_mut() else {
            return Err(AssemblyError("indirect jumps require linked code".into()));
        };

        let run = GPR64[usize::from(self.registers.run)];
        let next = offset_of!(RunContext, next) as i32;
        let status = offset_of!(RunContext, status) as i32;
        let exit = offset_of!(RunContext, exit) as i32;
        let address = GPR64[target];

        let mut code = CodeAssembler::new(64)?;

        if bits == 32 {
            code.mov(GPR32[target], GPR32[target])?;
        }

        if environment.linking {
            let empty = environment.empty;
            let cell = environment.cells.allocate(empty) as u64;
            let ring_address = environment.ring as u64;
            let shift = environment.dispatch_shift;

            let [first, second] = self.scratches(target)?;
            let tag = offset_of!(DispatchEntry, tag) as i32;
            let link = offset_of!(DispatchEntry, link) as i32;
            let entries = offset_of!(ReturnRing, entries) as i32;
            let dispatch = offset_of!(RunContext, dispatch) as i32;

            let mut miss = code.create_label();
            let mut tier2 = code.create_label();
            let mut leave = code.create_label();

            if ring {
                code.mov(first, ring_address)?;
                code.mov(r11, qword_ptr(first))?;
                code.shl(r11, 4)?;
                code.cmp(qword_ptr(first + r11 + (entries + tag)), address)?;
                code.jne(miss)?;
                code.mov(r11, qword_ptr(first + r11 + (entries + link)))?;
                code.mov(r11, qword_ptr(r11))?;
                code.test(r11, r11)?;
                code.jz(miss)?;
                code.sub(qword_ptr(first), 1)?;
                code.and(qword_ptr(first), RETURN_SLOTS as i32 - 1)?;
                code.jmp(r11)?;
                code.set_label(&mut miss)?;
            }

            code.mov(second, cell)?;
            code.cmp(qword_ptr(second + tag), address)?;
            code.jne(tier2)?;
            code.mov(r11, qword_ptr(second + link))?;
            code.mov(r11, qword_ptr(r11))?;
            code.test(r11, r11)?;
            code.jz(tier2)?;
            code.jmp(r11)?;

            code.set_label(&mut tier2)?;
            code.mov(r11, address)?;

            if shift != 0 {
                code.shr(r11, shift)?;
            }

            code.mov(first, address)?;
            code.shr(first, link::KEY_MIX_SHIFT)?;
            code.xor(r11, first)?;
            code.and(r11d, DISPATCH_SLOTS as i32 - 1)?;
            code.shl(r11, 4)?;
            code.add(r11, qword_ptr(run + dispatch))?;
            code.cmp(qword_ptr(r11 + tag), address)?;
            code.jne(leave)?;
            code.mov(r11, qword_ptr(r11 + link))?;
            code.mov(qword_ptr(second + tag), address)?;
            code.mov(qword_ptr(second + link), r11)?;
            code.mov(r11, qword_ptr(r11))?;
            code.test(r11, r11)?;
            code.jz(leave)?;
            code.jmp(r11)?;

            code.set_label(&mut leave)?;
        }

        code.mov(qword_ptr(run + next), address)?;
        code.mov(qword_ptr(run + status), link::CONTINUE as i32)?;
        code.jmp(qword_ptr(run + exit))?;

        self.append(&mut code)
    }

    fn push_return(&mut self, scratch: usize, address: u64) -> Result<(), AssemblyError> {
        let Some(environment) = self.environment.as_deref_mut() else {
            return Err(AssemblyError(
                "return stack pushes require linked code".into(),
            ));
        };

        if !environment.linking {
            return Ok(());
        }

        let ring = environment.ring as u64;
        let cell = environment.links.entry(address).or_default().entry.as_ptr() as u64;
        let scratch = GPR64[scratch];
        let tag = offset_of!(ReturnRing, entries) as i32 + offset_of!(DispatchEntry, tag) as i32;
        let link = offset_of!(ReturnRing, entries) as i32 + offset_of!(DispatchEntry, link) as i32;

        self.code.mov(scratch, ring)?;
        self.code.mov(r11, qword_ptr(scratch))?;
        self.code.add(r11, 1)?;
        self.code.and(r11d, RETURN_SLOTS as i32 - 1)?;
        self.code.mov(qword_ptr(scratch), r11)?;
        self.code.shl(r11, 4)?;
        self.code.add(r11, scratch)?;
        self.code.mov(scratch, address)?;
        self.code.mov(qword_ptr(r11 + tag), scratch)?;
        self.code.mov(scratch, cell)?;
        self.code.mov(qword_ptr(r11 + link), scratch)?;

        Ok(())
    }

    fn insert_patch_point(
        &mut self,
        offset: usize,
        size: u32,
        address_register: PhysicalRegister,
        kind: PatchKind,
    ) -> Result<(), AssemblyError> {
        self.flush()?;

        for _ in (self.length - offset)..5 {
            self.code.nop()?;
        }
        self.flush()?;

        self.patch_sites.push(PatchSite {
            offset,
            continuation_offset: self.length,
            size,
            address_register,
            kind,
        });

        Ok(())
    }

    fn branch(&mut self, code: Code) -> Result<usize, AssemblyError> {
        self.flush()?;

        let jump = iced_x86::Instruction::with_branch(code, 0)?;
        self.length += self.encoder.encode(&jump, self.length as u64)?;

        Ok(self.length - 4)
    }

    fn jump_to_epilogue(&mut self, code: Code) -> Result<(), AssemblyError> {
        let fixup = self.branch(code)?;
        self.fixups.push(fixup);

        Ok(())
    }

    fn jump(&mut self, code: Code, target: u64) -> Result<(), AssemblyError> {
        if !self.linked {
            return Err(AssemblyError("jumps require linked code".into()));
        }

        let displacement = self.branch(code)?;
        self.edges.push((displacement, target));

        Ok(())
    }

    fn context(&self) -> AsmRegister64 {
        GPR64[usize::from(self.registers.context)]
    }

    fn memory(&self) -> AsmRegister64 {
        GPR64[usize::from(self.registers.memory)]
    }

    fn register(&self, register: PhysicalRegister) -> Result<usize, AssemblyError> {
        if !self.registers.allocatable.contains(&register) {
            return Err(AssemblyError(
                "reserved or unsupported physical register".into(),
            ));
        }

        Ok(usize::from(register.number()))
    }

    fn spill_offset(&self, slot: SpillSlot) -> Result<i32, AssemblyError> {
        self.spill_offsets
            .get(slot.index())
            .copied()
            .ok_or_else(|| AssemblyError("spill slot out of range".into()))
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

    fn capture_flags(&mut self, destination: usize) -> Result<(), AssemblyError> {
        self.code.pushfq()?;
        self.code.pop(GPR64[destination])?;
        Ok(())
    }

    fn compare(
        &mut self,
        comparison: &Comparison,
        registers: &[PhysicalRegister],
    ) -> Result<(), AssemblyError> {
        if comparison.reuse_flags {
            return Ok(());
        }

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

    fn predicate(
        &mut self,
        predicate: &Predicate,
        registers: &[PhysicalRegister],
    ) -> Result<HostCondition, AssemblyError> {
        match *predicate {
            Predicate::Compare(comparison) => {
                self.compare(&comparison, registers)?;
                Ok(condition_code(comparison.condition))
            }
            Predicate::Flags { value, condition } => {
                if let FlagValue::Saved(_) = value {
                    let flags = GPR32[usize::from(registers[0].number())];
                    let (bit, host) = match condition {
                        FlagCondition::Carry => (0u32, HostCondition::Below),
                        FlagCondition::NotCarry => (0, HostCondition::AboveOrEqual),
                        FlagCondition::Zero => (6, HostCondition::Below),
                        FlagCondition::NotZero => (6, HostCondition::AboveOrEqual),
                        FlagCondition::Negative => (7, HostCondition::Below),
                        FlagCondition::NotNegative => (7, HostCondition::AboveOrEqual),
                        FlagCondition::Overflow => (11, HostCondition::Below),
                        FlagCondition::NotOverflow => (11, HostCondition::AboveOrEqual),
                        FlagCondition::Less
                        | FlagCondition::GreaterEqual
                        | FlagCondition::LessEqual
                        | FlagCondition::Greater => {
                            let (mask, host) = match condition {
                                FlagCondition::Less => (0x80, HostCondition::NotEqual),
                                FlagCondition::GreaterEqual => (0x80, HostCondition::Equal),
                                FlagCondition::LessEqual => (0xc0, HostCondition::NotEqual),
                                _ => (0xc0, HostCondition::Equal),
                            };

                            self.code.mov(r11d, flags)?;
                            self.code.shr(r11d, 4)?;
                            self.code.xor(r11d, flags)?;
                            self.code.test(r11d, mask)?;

                            return Ok(host);
                        }
                    };

                    self.code.bt(flags, bit)?;

                    return Ok(host);
                }

                Ok(match condition {
                    FlagCondition::Zero => HostCondition::Equal,
                    FlagCondition::NotZero => HostCondition::NotEqual,
                    FlagCondition::Carry => HostCondition::Below,
                    FlagCondition::NotCarry => HostCondition::AboveOrEqual,
                    FlagCondition::Negative => HostCondition::Negative,
                    FlagCondition::NotNegative => HostCondition::NotNegative,
                    FlagCondition::Overflow => HostCondition::Overflow,
                    FlagCondition::NotOverflow => HostCondition::NotOverflow,
                    FlagCondition::Less => HostCondition::Less,
                    FlagCondition::GreaterEqual => HostCondition::GreaterOrEqual,
                    FlagCondition::LessEqual => HostCondition::LessOrEqual,
                    FlagCondition::Greater => HostCondition::Greater,
                })
            }
        }
    }

    fn set_condition(
        &mut self,
        condition: HostCondition,
        destination: usize,
    ) -> Result<(), AssemblyError> {
        match condition {
            HostCondition::Equal => self.code.sete(GPR8[destination])?,
            HostCondition::NotEqual => self.code.setne(GPR8[destination])?,
            HostCondition::Below => self.code.setb(GPR8[destination])?,
            HostCondition::BelowOrEqual => self.code.setbe(GPR8[destination])?,
            HostCondition::Above => self.code.seta(GPR8[destination])?,
            HostCondition::AboveOrEqual => self.code.setae(GPR8[destination])?,
            HostCondition::Less => self.code.setl(GPR8[destination])?,
            HostCondition::LessOrEqual => self.code.setle(GPR8[destination])?,
            HostCondition::Greater => self.code.setg(GPR8[destination])?,
            HostCondition::GreaterOrEqual => self.code.setge(GPR8[destination])?,
            HostCondition::Negative => self.code.sets(GPR8[destination])?,
            HostCondition::NotNegative => self.code.setns(GPR8[destination])?,
            HostCondition::Overflow => self.code.seto(GPR8[destination])?,
            HostCondition::NotOverflow => self.code.setno(GPR8[destination])?,
        }
        self.code.movzx(GPR32[destination], GPR8[destination])?;
        Ok(())
    }

    fn cold_stores(
        stores: &[StateStore],
        locations: &[Location],
    ) -> Result<Vec<(StateField, StoreSource)>, AssemblyError> {
        let mut locations = locations.iter();
        let mut resolved = Vec::with_capacity(stores.len());

        for store in stores {
            let source = match store.value {
                StoreValue::Constant(value) => StoreSource::Constant(value),
                StoreValue::Register(_) => match locations.next() {
                    Some(&location) => StoreSource::Location(location),
                    None => return Err(AssemblyError("missing state store location".into())),
                },
            };

            resolved.push((store.field, source));
        }

        if locations.next().is_some() {
            return Err(AssemblyError("unused state store location".into()));
        }

        Ok(resolved)
    }

    fn store_state(&mut self, field: StateField, source: StoreSource) -> Result<(), AssemblyError> {
        let context = self.context();

        match (field, source) {
            (StateField::Context(slot), StoreSource::Constant(value)) => {
                let target = context + slot.offset;

                match slot.bits {
                    8 => self.code.mov(byte_ptr(target), value as u8 as i32)?,
                    16 => self.code.mov(word_ptr(target), value as u16 as i32)?,
                    32 => self.code.mov(dword_ptr(target), value as u32)?,
                    64 => match i32::try_from(value as i64) {
                        Ok(value) => self.code.mov(qword_ptr(target), value)?,
                        Err(_) => {
                            self.code.mov(r11, value)?;
                            self.code.mov(qword_ptr(target), r11)?;
                        }
                    },
                    _ => return Err(AssemblyError("unsupported state store width".into())),
                }
            }
            (StateField::Context(slot), StoreSource::Location(location)) => {
                let target = context + slot.offset;
                let source = match location {
                    Location::Register(register) if register.class() == RegisterClass::Float => {
                        let source = XMM[self.register(register)?];

                        match slot.bits {
                            32 => self.code.movss(dword_ptr(target), source)?,
                            64 => self.code.movsd_2(qword_ptr(target), source)?,
                            _ => {
                                return Err(AssemblyError(
                                    "unsupported floating point state store width".into(),
                                ));
                            }
                        }

                        return Ok(());
                    }
                    Location::Register(register) => self.register(register)?,
                    Location::Spill(slot) => {
                        let offset = self.spill_offset(slot)?;
                        self.code.mov(r11, qword_ptr(rsp + offset))?;

                        11
                    }
                };

                match slot.bits {
                    8 => self.code.mov(byte_ptr(target), GPR8[source])?,
                    16 => self.code.mov(word_ptr(target), GPR16[source])?,
                    32 => self.code.mov(dword_ptr(target), GPR32[source])?,
                    64 => self.code.mov(qword_ptr(target), GPR64[source])?,
                    _ => return Err(AssemblyError("unsupported state store width".into())),
                }
            }
            (StateField::Pinned(field), source) => {
                let pinned = usize::from(field.register.number());

                match source {
                    StoreSource::Constant(value) => self.constant(pinned, value)?,
                    StoreSource::Location(Location::Register(register)) => {
                        let source = self.register(register)?;

                        sized!(field.slot.bits, "unsupported pinned field width", |gpr| {
                            self.code.mov(gpr[pinned], gpr[source])?
                        });
                    }
                    StoreSource::Location(Location::Spill(slot)) => {
                        let offset = self.spill_offset(slot)?;

                        match field.slot.bits {
                            32 => self.code.mov(GPR32[pinned], dword_ptr(rsp + offset))?,
                            64 => self.code.mov(GPR64[pinned], qword_ptr(rsp + offset))?,
                            _ => {
                                return Err(AssemblyError("unsupported pinned field width".into()));
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn cold_call(&mut self, call: ColdCall) -> Result<(), AssemblyError> {
        self.check_convention(call.convention)?;

        for field in &call.flushed {
            link::store_field(&mut self.code, self.registers.context, field)?;
        }

        let clobbers = call.convention.clobbers();
        let (integers, floats): (Vec<_>, Vec<_>) = self
            .registers
            .allocatable
            .iter()
            .copied()
            .filter(|&register| clobbers.contains(register))
            .partition(|register| register.class() == RegisterClass::Integer);

        let shadow = match call.convention {
            CallingConvention::Windows => 32,
            CallingConvention::SystemV => 0,
        };
        let float_base = (shadow + integers.len() * 8).next_multiple_of(16);
        let frame = (float_base + floats.len() * 16).next_multiple_of(16) as i32;
        let integer_offset = |index: usize| (shadow + index * 8) as i32;
        let float_offset = |index: usize| (float_base + index * 16) as i32;

        self.code.sub(rsp, frame)?;

        for (index, &register) in integers.iter().enumerate() {
            let register = GPR64[self.register(register)?];
            self.code
                .mov(qword_ptr(rsp + integer_offset(index)), register)?;
        }

        for (index, &register) in floats.iter().enumerate() {
            let register = XMM[self.register(register)?];
            self.code
                .movups(xmmword_ptr(rsp + float_offset(index)), register)?;
        }

        let context = self.context();
        let first = call.convention.argument_register(0).unwrap();
        self.code.mov(GPR64[usize::from(first.number())], context)?;

        for (index, &location) in call.arguments.iter().enumerate() {
            let Some(argument) = call.convention.argument_register(index + 1) else {
                return Err(AssemblyError("too many host call arguments".into()));
            };
            let argument = GPR64[usize::from(argument.number())];

            match location {
                Location::Register(register) => {
                    match integers.iter().position(|&saved| saved == register) {
                        Some(saved) => {
                            self.code
                                .mov(argument, qword_ptr(rsp + integer_offset(saved)))?;
                        }
                        None => self.code.mov(argument, GPR64[self.register(register)?])?,
                    }
                }
                Location::Spill(slot) => {
                    let offset = self.spill_offset(slot)?;
                    self.code.mov(argument, qword_ptr(rsp + frame + offset))?;
                }
            }
        }

        self.constant(11, call.address as u64)?;
        self.code.call(r11)?;

        if call.destination.is_some() {
            match call.return_bits {
                32 => self.code.mov(r11d, eax)?,
                _ => self.code.mov(r11, rax)?,
            }
        }

        for (index, &register) in integers.iter().enumerate() {
            if Some(register) != call.destination {
                let register = GPR64[self.register(register)?];
                self.code
                    .mov(register, qword_ptr(rsp + integer_offset(index)))?;
            }
        }

        for (index, &register) in floats.iter().enumerate() {
            let register = XMM[self.register(register)?];
            self.code
                .movups(register, xmmword_ptr(rsp + float_offset(index)))?;
        }

        self.code.add(rsp, frame)?;

        if let Some(destination) = call.destination {
            self.code.mov(GPR64[self.register(destination)?], r11)?;
        }

        for field in &call.reloaded {
            link::load_field(&mut self.code, self.registers.context, field)?;
        }

        let displacement = self.branch(Code::Jmp_rel32_64)?;
        self.branches.push((displacement, call.resume));

        Ok(())
    }

    fn emit_cold_paths(&mut self) -> Result<(), AssemblyError> {
        for path in std::mem::take(&mut self.cold) {
            self.flush()?;
            self.branches.push((path.branch, self.length));

            for (field, source) in path.stores {
                self.store_state(field, source)?;
            }

            match path.exit {
                ColdExit::Return => self.jump_to_epilogue(Code::Jmp_rel32_64)?,
                ColdExit::Call(call) => self.cold_call(call)?,
            }
        }

        self.flush()
    }

    fn call_memory(
        &mut self,
        size: u32,
        convention: CallingConvention,
        callback: usize,
    ) -> Result<(), AssemblyError> {
        self.check_convention(convention)?;

        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(AssemblyError("invalid memory access size".into()));
        }

        let memory = self.memory();
        let user = offset_of!(MemoryAccessCallbacks, user_context) as i32;
        let first = usize::from(convention.argument_register(0).unwrap().number());
        let third = usize::from(convention.argument_register(2).unwrap().number());

        self.code.mov(GPR64[first], qword_ptr(memory + user))?;
        self.code.mov(GPR32[third], size)?;
        self.code.call(qword_ptr(memory + callback as i32))?;

        Ok(())
    }
}

impl Emitter<Instruction> for Assembler<'_, '_> {
    type Error = AssemblyError;

    fn emit_instruction(
        &mut self,
        instruction: &Instruction,
        registers: &[PhysicalRegister],
        locations: &[Location],
    ) -> Result<(), AssemblyError> {
        self.remaining -= 1;

        let register = |index: usize| usize::from(registers[index].number());
        let context = self.context();
        let memory = self.memory();

        match *instruction {
            Instruction::Divide { signed, bits, .. } => match (signed, bits) {
                (true, 32) => {
                    self.code.cdq()?;
                    self.code.idiv(ecx)?;
                }
                (true, 64) => {
                    self.code.cqo()?;
                    self.code.idiv(rcx)?;
                }
                (false, 32) => {
                    self.code.xor(edx, edx)?;
                    self.code.div(ecx)?;
                }
                (false, 64) => {
                    self.code.xor(edx, edx)?;
                    self.code.div(rcx)?;
                }
                _ => return Err(AssemblyError("unsupported division width".into())),
            },
            Instruction::FloatMultiplyAdd { bits, subtract, .. } => {
                let destination = XMM[register(3)];
                let right = XMM[register(1)];
                let addend = XMM[register(2)];

                match (subtract, bits) {
                    (false, 32) => self.code.vfmadd213ss(destination, right, addend)?,
                    (false, 64) => self.code.vfmadd213sd(destination, right, addend)?,
                    (true, 32) => self.code.vfmsub213ss(destination, right, addend)?,
                    (true, 64) => self.code.vfmsub213sd(destination, right, addend)?,
                    _ => return Err(AssemblyError("unsupported fma width".into())),
                }
            }
            Instruction::FloatCompare {
                condition, bits, ..
            } => {
                let left = XMM[register(0)];
                let right = XMM[register(1)];
                let destination = register(2);

                match bits {
                    32 => self.code.ucomiss(left, right)?,
                    64 => self.code.ucomisd(left, right)?,
                    _ => {
                        return Err(AssemblyError(
                            "unsupported floating point comparison width".into(),
                        ));
                    }
                }

                match condition {
                    jit_gir::FloatCondition::Eq => self.code.sete(GPR8[destination])?,
                    jit_gir::FloatCondition::Ne => self.code.setne(GPR8[destination])?,
                    jit_gir::FloatCondition::Lt => self.code.setb(GPR8[destination])?,
                    jit_gir::FloatCondition::Le => self.code.setbe(GPR8[destination])?,
                    jit_gir::FloatCondition::Gt => self.code.seta(GPR8[destination])?,
                    jit_gir::FloatCondition::Ge => self.code.setae(GPR8[destination])?,
                    jit_gir::FloatCondition::Ordered => self.code.setnp(GPR8[destination])?,
                    jit_gir::FloatCondition::Unordered => self.code.setp(GPR8[destination])?,
                }

                match condition {
                    jit_gir::FloatCondition::Eq
                    | jit_gir::FloatCondition::Lt
                    | jit_gir::FloatCondition::Le => {
                        self.code.setnp(r11b)?;
                        self.code.and(GPR8[destination], r11b)?;
                    }
                    jit_gir::FloatCondition::Ne => {
                        self.code.setp(r11b)?;
                        self.code.or(GPR8[destination], r11b)?;
                    }
                    _ => {}
                }

                self.code.movzx(GPR32[destination], GPR8[destination])?;
            }
            Instruction::FloatUnary {
                operation,
                from,
                to,
                ..
            } => {
                let source = register(0);
                let destination = register(1);
                match (operation, from, to) {
                    (jit_gir::Opcode::Bitcast, jit_gir::Type::I32, jit_gir::Type::F32) => {
                        self.code.movd(XMM[destination], GPR32[source])?
                    }
                    (jit_gir::Opcode::Bitcast, jit_gir::Type::F32, jit_gir::Type::I32) => {
                        self.code.movd(GPR32[destination], XMM[source])?
                    }
                    (jit_gir::Opcode::Bitcast, jit_gir::Type::I64, jit_gir::Type::F64) => {
                        self.code.movq(XMM[destination], GPR64[source])?
                    }
                    (jit_gir::Opcode::Bitcast, jit_gir::Type::F64, jit_gir::Type::I64) => {
                        self.code.movq(GPR64[destination], XMM[source])?
                    }
                    (jit_gir::Opcode::Fconvert, jit_gir::Type::F32, jit_gir::Type::F64) => {
                        self.code.cvtss2sd(XMM[destination], XMM[source])?
                    }
                    (jit_gir::Opcode::Fconvert, jit_gir::Type::F64, jit_gir::Type::F32) => {
                        self.code.cvtsd2ss(XMM[destination], XMM[source])?
                    }
                    (jit_gir::Opcode::FfromSint, jit_gir::Type::I32, jit_gir::Type::F32) => {
                        self.code.cvtsi2ss(XMM[destination], GPR32[source])?;
                    }
                    (jit_gir::Opcode::FfromSint, jit_gir::Type::I32, jit_gir::Type::F64) => {
                        self.code.cvtsi2sd(XMM[destination], GPR32[source])?;
                    }
                    (
                        jit_gir::Opcode::FtoSintSat,
                        jit_gir::Type::F32 | jit_gir::Type::F64,
                        jit_gir::Type::I32,
                    ) => {
                        let mut code = CodeAssembler::new(64)?;
                        let mut nan = code.create_label();
                        let mut overflow = code.create_label();
                        let mut maximum = code.create_label();
                        let mut done = code.create_label();

                        if from == jit_gir::Type::F32 {
                            code.cvttss2si(GPR64[destination], XMM[source])?;
                            code.ucomiss(XMM[source], XMM[source])?;
                        } else {
                            code.cvttsd2si(GPR64[destination], XMM[source])?;
                            code.ucomisd(XMM[source], XMM[source])?;
                        }

                        code.jp(nan)?;
                        code.cmp(GPR64[destination], i32::MAX)?;
                        code.jg(maximum)?;
                        code.cmp(GPR64[destination], i32::MIN)?;
                        code.jl(overflow)?;
                        code.mov(GPR32[destination], GPR32[destination])?;
                        code.jmp(done)?;
                        code.set_label(&mut overflow)?;

                        if from == jit_gir::Type::F32 {
                            code.movd(r11d, XMM[source])?;
                            code.test(r11d, r11d)?;
                        } else {
                            code.movq(r11, XMM[source])?;
                            code.test(r11, r11)?;
                        }

                        code.jns(maximum)?;
                        code.mov(GPR32[destination], i32::MIN as u32)?;
                        code.jmp(done)?;
                        code.set_label(&mut maximum)?;
                        code.mov(GPR32[destination], i32::MAX as u32)?;
                        code.jmp(done)?;
                        code.set_label(&mut nan)?;
                        code.xor(GPR32[destination], GPR32[destination])?;
                        code.set_label(&mut done)?;
                        code.nop()?;
                        self.append(&mut code)?;
                    }
                    (jit_gir::Opcode::Fsqrt, jit_gir::Type::F32, jit_gir::Type::F32) => {
                        self.code.sqrtss(XMM[destination], XMM[source])?
                    }
                    (jit_gir::Opcode::Fsqrt, jit_gir::Type::F64, jit_gir::Type::F64) => {
                        self.code.sqrtsd(XMM[destination], XMM[source])?
                    }
                    _ => {
                        return Err(AssemblyError(
                            "unsupported floating point unary operation".into(),
                        ));
                    }
                }
            }
            Instruction::FloatBinary {
                operation, bits, ..
            } => {
                let destination = XMM[register(2)];
                let right = XMM[register(1)];
                match (operation, bits) {
                    (jit_gir::Opcode::Fadd, 32) => self.code.addss(destination, right)?,
                    (jit_gir::Opcode::Fadd, 64) => self.code.addsd(destination, right)?,
                    (jit_gir::Opcode::Fsub, 32) => self.code.subss(destination, right)?,
                    (jit_gir::Opcode::Fsub, 64) => self.code.subsd(destination, right)?,
                    (jit_gir::Opcode::Fmul, 32) => self.code.mulss(destination, right)?,
                    (jit_gir::Opcode::Fmul, 64) => self.code.mulsd(destination, right)?,
                    (jit_gir::Opcode::Fdiv, 32) => self.code.divss(destination, right)?,
                    (jit_gir::Opcode::Fdiv, 64) => self.code.divsd(destination, right)?,
                    (jit_gir::Opcode::Fadd, 128) => self.code.addps(destination, right)?,
                    (jit_gir::Opcode::Fsub, 128) => self.code.subps(destination, right)?,
                    (jit_gir::Opcode::Fmul, 128) => self.code.mulps(destination, right)?,
                    (jit_gir::Opcode::Fdiv, 128) => self.code.divps(destination, right)?,
                    (jit_gir::Opcode::Fmin, 32) => self.code.minss(destination, right)?,
                    (jit_gir::Opcode::Fmin, 64) => self.code.minsd(destination, right)?,
                    (jit_gir::Opcode::Fmin, 128) => self.code.minps(destination, right)?,
                    (jit_gir::Opcode::Fmax, 32) => self.code.maxss(destination, right)?,
                    (jit_gir::Opcode::Fmax, 64) => self.code.maxsd(destination, right)?,
                    (jit_gir::Opcode::Fmax, 128) => self.code.maxps(destination, right)?,
                    _ => return Err(AssemblyError("unsupported floating point operation".into())),
                }
            }
            Instruction::Shuffle { selector, .. } => {
                self.code
                    .shufps(XMM[register(2)], XMM[register(1)], u32::from(selector))?;
            }
            Instruction::ExtractLane { lane, .. } => {
                self.code
                    .pshufd(XMM[register(1)], XMM[register(0)], u32::from(lane))?;
            }
            Instruction::LoadContext { bits, offset, .. }
                if registers[0].class() == RegisterClass::Float =>
            {
                match bits {
                    32 => self
                        .code
                        .movss(XMM[register(0)], dword_ptr(context + offset))?,
                    64 => self
                        .code
                        .movsd_2(XMM[register(0)], qword_ptr(context + offset))?,
                    _ => {
                        return Err(AssemblyError(
                            "unsupported floating point load width".into(),
                        ));
                    }
                }
            }
            Instruction::StoreContext { bits, offset, .. }
                if registers[0].class() == RegisterClass::Float =>
            {
                match bits {
                    32 => self
                        .code
                        .movss(dword_ptr(context + offset), XMM[register(0)])?,
                    64 => self
                        .code
                        .movsd_2(qword_ptr(context + offset), XMM[register(0)])?,
                    _ => {
                        return Err(AssemblyError(
                            "unsupported floating point store width".into(),
                        ));
                    }
                }
            }
            Instruction::Constant { bits, value, .. } => {
                if !matches!(bits, 32 | 64) {
                    return Err(AssemblyError("unsupported constant width".into()));
                }

                self.constant(register(0), value)?;
            }
            Instruction::ContextAddress { .. } => {
                self.code.mov(GPR64[register(0)], context)?;
            }
            Instruction::LoadContext { bits, offset, .. } => {
                let destination = register(0);

                match bits {
                    8 => self
                        .code
                        .movzx(GPR32[destination], byte_ptr(context + offset))?,
                    16 => self
                        .code
                        .movzx(GPR32[destination], word_ptr(context + offset))?,
                    32 => self
                        .code
                        .mov(GPR32[destination], dword_ptr(context + offset))?,
                    64 => self
                        .code
                        .mov(GPR64[destination], qword_ptr(context + offset))?,
                    _ => return Err(AssemblyError("unsupported context load width".into())),
                }
            }
            Instruction::StoreContext { bits, offset, .. } => {
                let source = register(0);

                match bits {
                    8 => self.code.mov(byte_ptr(context + offset), GPR8[source])?,
                    16 => self.code.mov(word_ptr(context + offset), GPR16[source])?,
                    32 => self.code.mov(dword_ptr(context + offset), GPR32[source])?,
                    64 => self.code.mov(qword_ptr(context + offset), GPR64[source])?,
                    _ => return Err(AssemblyError("unsupported context store width".into())),
                }
            }
            Instruction::ReadPinned { field, .. } => {
                let destination = register(0);
                let pinned = usize::from(field.register.number());

                sized!(field.slot.bits, "unsupported pinned field width", |gpr| {
                    self.code.mov(gpr[destination], gpr[pinned])?
                });
            }
            Instruction::WritePinned { field, .. } => {
                let source = register(0);
                let pinned = usize::from(field.register.number());

                sized!(field.slot.bits, "unsupported pinned field width", |gpr| {
                    self.code.mov(gpr[pinned], gpr[source])?
                });
            }
            Instruction::FlushPinned { field } => {
                link::store_field(&mut self.code, self.registers.context, &field)?;
            }
            Instruction::ReloadPinned { field } => {
                link::load_field(&mut self.code, self.registers.context, &field)?;
            }
            Instruction::Binary {
                operation: BinaryOperation::And,
                bits: 32 | 64,
                output_flags: None,
                right: Source::Immediate(immediate @ (0xff | 0xffff)),
                ..
            } => {
                let destination = register(registers.len() - 1);

                if immediate == 0xff {
                    self.code.movzx(GPR32[destination], GPR8[destination])?;
                } else {
                    self.code.movzx(GPR32[destination], GPR16[destination])?;
                }
            }
            Instruction::Binary {
                operation,
                bits,
                output_flags,
                right: Source::Immediate(immediate),
                ..
            } => {
                let saved = matches!(output_flags, Some(FlagValue::Saved(_)));
                let destination = register(0);

                sized!(bits, "unsupported arithmetic width", |gpr| {
                    let destination = gpr[destination];

                    match operation {
                        BinaryOperation::Add => self.code.add(destination, immediate)?,
                        BinaryOperation::Subtract => self.code.sub(destination, immediate)?,
                        BinaryOperation::And => self.code.and(destination, immediate)?,
                        BinaryOperation::Or => self.code.or(destination, immediate)?,
                        BinaryOperation::Xor => self.code.xor(destination, immediate)?,
                        BinaryOperation::Multiply => {
                            self.code.imul_3(destination, destination, immediate)?
                        }
                        BinaryOperation::ShiftLeft => {
                            self.code.shl(destination, immediate as u32)?
                        }
                        BinaryOperation::ShiftRightLogical => {
                            self.code.shr(destination, immediate as u32)?
                        }
                        BinaryOperation::ShiftRightArithmetic => {
                            self.code.sar(destination, immediate as u32)?
                        }
                        BinaryOperation::RotateRight => {
                            self.code.ror(destination, immediate as u32)?
                        }
                    }
                });

                if output_flags.is_some() {
                    if matches!(operation, BinaryOperation::Subtract) {
                        self.code.cmc()?;
                    }
                    if saved {
                        self.capture_flags(register(registers.len() - 1))?;
                    }
                }
            }
            Instruction::Binary {
                operation,
                bits,
                output_flags,
                ..
            } => {
                let right = register(1);
                let saved = matches!(output_flags, Some(FlagValue::Saved(_)));
                let destination = register(0);

                sized!(bits, "unsupported arithmetic width", |gpr| {
                    let (destination, right) = (gpr[destination], gpr[right]);

                    match operation {
                        BinaryOperation::Add => self.code.add(destination, right)?,
                        BinaryOperation::Subtract => self.code.sub(destination, right)?,
                        BinaryOperation::And => self.code.and(destination, right)?,
                        BinaryOperation::Or => self.code.or(destination, right)?,
                        BinaryOperation::Xor => self.code.xor(destination, right)?,
                        BinaryOperation::Multiply => self.code.imul_2(destination, right)?,
                        BinaryOperation::ShiftLeft => self.code.shl(destination, cl)?,
                        BinaryOperation::ShiftRightLogical => self.code.shr(destination, cl)?,
                        BinaryOperation::ShiftRightArithmetic => self.code.sar(destination, cl)?,
                        BinaryOperation::RotateRight => self.code.ror(destination, cl)?,
                    }
                });

                if output_flags.is_some() {
                    if matches!(operation, BinaryOperation::Subtract) {
                        self.code.cmc()?;
                    }
                    if saved {
                        self.capture_flags(register(registers.len() - 1))?;
                    }
                }
            }
            Instruction::Carry {
                operation,
                bits,
                output_flags,
                right,
                ..
            } => {
                let saved = matches!(output_flags, Some(FlagValue::Saved(_)));
                let carry = match right {
                    Source::Immediate(_) => register(1),
                    Source::Register(_) => register(2),
                };
                let destination = register(0);

                self.code.bt(GPR32[carry], 0u32)?;

                if matches!(operation, CarryOperation::Subtract) {
                    self.code.cmc()?;
                }

                sized!(bits, "unsupported arithmetic width", |gpr| {
                    let destination = gpr[destination];

                    match (operation, right) {
                        (CarryOperation::Add, Source::Immediate(immediate)) => {
                            self.code.adc(destination, immediate)?;
                        }
                        (CarryOperation::Subtract, Source::Immediate(immediate)) => {
                            self.code.sbb(destination, immediate)?;
                        }
                        (CarryOperation::Add, Source::Register(_)) => {
                            self.code.adc(destination, gpr[register(1)])?;
                        }
                        (CarryOperation::Subtract, Source::Register(_)) => {
                            self.code.sbb(destination, gpr[register(1)])?;
                        }
                    }
                });

                if output_flags.is_some() {
                    if matches!(operation, CarryOperation::Subtract) {
                        self.code.cmc()?;
                    }
                    if saved {
                        self.capture_flags(register(registers.len() - 1))?;
                    }
                }
            }
            Instruction::Compare { comparison, .. } => {
                self.compare(&comparison, registers)?;
                let destination = register(registers.len() - 1);
                self.set_condition(condition_code(comparison.condition), destination)?;
            }
            Instruction::TestFlags {
                flags, condition, ..
            } => {
                let condition = self.predicate(
                    &Predicate::Flags {
                        value: flags,
                        condition,
                    },
                    registers,
                )?;
                self.set_condition(condition, register(registers.len() - 1))?;
            }
            Instruction::Select { condition, .. }
                if registers
                    .last()
                    .is_some_and(|register| register.class() == RegisterClass::Float) =>
            {
                let condition = self.predicate(&condition, registers)?;
                let mut code = CodeAssembler::new(64)?;
                let mut done = code.create_label();

                match condition {
                    HostCondition::Equal => code.jne(done)?,
                    HostCondition::NotEqual => code.je(done)?,
                    HostCondition::Below => code.jae(done)?,
                    HostCondition::BelowOrEqual => code.ja(done)?,
                    HostCondition::Above => code.jbe(done)?,
                    HostCondition::AboveOrEqual => code.jb(done)?,
                    HostCondition::Less => code.jge(done)?,
                    HostCondition::LessOrEqual => code.jg(done)?,
                    HostCondition::Greater => code.jle(done)?,
                    HostCondition::GreaterOrEqual => code.jl(done)?,
                    HostCondition::Negative => code.jns(done)?,
                    HostCondition::NotNegative => code.js(done)?,
                    HostCondition::Overflow => code.jno(done)?,
                    HostCondition::NotOverflow => code.jo(done)?,
                }

                let on_true = XMM[register(registers.len() - 3)];
                let destination = XMM[register(registers.len() - 1)];
                code.movaps(destination, on_true)?;
                code.set_label(&mut done)?;
                code.nop()?;
                self.append(&mut code)?;
            }
            Instruction::Select {
                bits, condition, ..
            } => {
                let condition = self.predicate(&condition, registers)?;

                let on_true = register(registers.len() - 3);
                let destination = register(registers.len() - 1);

                sized!(bits, "unsupported select width", |gpr| {
                    let (destination, on_true) = (gpr[destination], gpr[on_true]);

                    match condition {
                        HostCondition::Equal => self.code.cmove(destination, on_true)?,
                        HostCondition::NotEqual => self.code.cmovne(destination, on_true)?,
                        HostCondition::Below => self.code.cmovb(destination, on_true)?,
                        HostCondition::BelowOrEqual => self.code.cmovbe(destination, on_true)?,
                        HostCondition::Above => self.code.cmova(destination, on_true)?,
                        HostCondition::AboveOrEqual => self.code.cmovae(destination, on_true)?,
                        HostCondition::Less => self.code.cmovl(destination, on_true)?,
                        HostCondition::LessOrEqual => self.code.cmovle(destination, on_true)?,
                        HostCondition::Greater => self.code.cmovg(destination, on_true)?,
                        HostCondition::GreaterOrEqual => self.code.cmovge(destination, on_true)?,
                        HostCondition::Negative => self.code.cmovs(destination, on_true)?,
                        HostCondition::NotNegative => self.code.cmovns(destination, on_true)?,
                        HostCondition::Overflow => self.code.cmovo(destination, on_true)?,
                        HostCondition::NotOverflow => self.code.cmovno(destination, on_true)?,
                    }
                });
            }
            Instruction::LoadMemory { size, bits, .. }
            | Instruction::LoadDirect { size, bits, .. }
                if !matches!(bits, 32 | 64) || size * 8 > bits =>
            {
                return Err(AssemblyError("invalid memory load width".into()));
            }
            Instruction::LoadMemory {
                size, convention, ..
            } => {
                let read = offset_of!(MemoryAccessCallbacks, read);
                self.call_memory(size, convention, read)?;
            }
            Instruction::StoreMemory {
                size, convention, ..
            } => {
                let write = offset_of!(MemoryAccessCallbacks, write);
                self.call_memory(size, convention, write)?;
            }
            Instruction::LoadDirect { size, .. } => {
                self.flush()?;
                let offset = self.length;
                let kind = PatchKind::Load {
                    destination: registers[1],
                };

                direct_access(&mut self.code, memory, size, registers[0], kind)?;
                self.insert_patch_point(offset, size, registers[0], kind)?;
            }
            Instruction::StoreDirect { size, .. } => {
                self.flush()?;
                let offset = self.length;
                let kind = PatchKind::Store {
                    source: registers[1],
                };

                direct_access(&mut self.code, memory, size, registers[0], kind)?;
                self.insert_patch_point(offset, size, registers[0], kind)?;
            }
            Instruction::LoadHost { size, offset, .. }
                if registers[1].class() == RegisterClass::Float =>
            {
                let address = GPR64[register(0)] + offset;
                let destination = XMM[register(1)];

                match size {
                    4 => self.code.movss(destination, dword_ptr(address))?,
                    8 => self.code.movsd_2(destination, qword_ptr(address))?,
                    16 => self.code.movups(destination, xmmword_ptr(address))?,
                    _ => return Err(AssemblyError("invalid float access size".into())),
                }
            }
            Instruction::LoadHost { size, offset, .. } => {
                let address = GPR64[register(0)] + offset;
                let destination = register(1);

                match size {
                    1 => self.code.movzx(GPR32[destination], byte_ptr(address))?,
                    2 => self.code.movzx(GPR32[destination], word_ptr(address))?,
                    4 => self.code.mov(GPR32[destination], dword_ptr(address))?,
                    8 => self.code.mov(GPR64[destination], qword_ptr(address))?,
                    _ => return Err(AssemblyError("invalid memory access size".into())),
                }
            }
            Instruction::StoreHost { size, offset, .. }
                if registers[1].class() == RegisterClass::Float =>
            {
                let address = GPR64[register(0)] + offset;
                let value = XMM[register(1)];

                match size {
                    4 => self.code.movss(dword_ptr(address), value)?,
                    8 => self.code.movsd_2(qword_ptr(address), value)?,
                    16 => self.code.movups(xmmword_ptr(address), value)?,
                    _ => return Err(AssemblyError("invalid float access size".into())),
                }
            }
            Instruction::StoreHost { size, offset, .. } => {
                let address = GPR64[register(0)] + offset;
                let value = register(1);

                match size {
                    1 => self.code.mov(byte_ptr(address), GPR8[value])?,
                    2 => self.code.mov(word_ptr(address), GPR16[value])?,
                    4 => self.code.mov(dword_ptr(address), GPR32[value])?,
                    8 => self.code.mov(qword_ptr(address), GPR64[value])?,
                    _ => return Err(AssemblyError("invalid memory access size".into())),
                }
            }
            Instruction::ByteSwap { size, .. } => {
                let destination = register(1);

                match size {
                    1 => self.code.movzx(GPR32[destination], GPR8[destination])?,
                    2 => {
                        self.code.rol(GPR16[destination], 8i32)?;
                        self.code.movzx(GPR32[destination], GPR16[destination])?;
                    }
                    4 => self.code.bswap(GPR32[destination])?,
                    8 => self.code.bswap(GPR64[destination])?,
                    _ => return Err(AssemblyError("invalid byte swap size".into())),
                }
            }
            Instruction::ZeroExtend { bits, .. } => {
                let destination = register(1);

                match bits {
                    8 => self.code.movzx(GPR64[destination], GPR8[destination])?,
                    16 => self.code.movzx(GPR64[destination], GPR16[destination])?,
                    32 => self.code.mov(GPR32[destination], GPR32[destination])?,
                    _ => return Err(AssemblyError("invalid zero extension width".into())),
                }
            }
            Instruction::SignExtend {
                bits,
                destination_bits,
                ..
            } => {
                let destination = register(1);

                match bits {
                    8 if destination_bits == 32 => {
                        self.code.movsx(GPR32[destination], GPR8[destination])?
                    }
                    16 if destination_bits == 32 => {
                        self.code.movsx(GPR32[destination], GPR16[destination])?
                    }
                    8 => self.code.movsx(GPR64[destination], GPR8[destination])?,
                    16 => self.code.movsx(GPR64[destination], GPR16[destination])?,
                    32 => self.code.movsxd(GPR64[destination], GPR32[destination])?,
                    _ => return Err(AssemblyError("invalid sign extension width".into())),
                }
            }
            Instruction::CountLeadingZeros { bits, .. } => {
                let destination = register(1);

                sized!(bits, "unsupported count width", |gpr| {
                    self.code.lzcnt(gpr[destination], gpr[destination])?
                });
            }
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
            Instruction::CallIf {
                condition,
                ref arguments,
                destination,
                address,
                return_bits,
                convention,
                ref stores,
                ref flushed,
                ref reloaded,
                ..
            } => {
                if address == 0 || !matches!(return_bits, 0 | 32 | 64) {
                    return Err(AssemblyError("invalid host call".into()));
                }

                let host = self.predicate(&condition, registers)?;
                let branch = self.branch(jump_code(host))?;
                let destination = destination.map(|_| registers[registers.len() - 1]);

                if let Some(destination) = destination {
                    let destination = GPR32[self.register(destination)?];
                    self.code.xor(destination, destination)?;
                }

                self.flush()?;

                let (arguments_locations, store_locations) = locations.split_at(arguments.len());

                self.cold.push(ColdPath {
                    branch,
                    stores: Self::cold_stores(stores, store_locations)?,
                    exit: ColdExit::Call(ColdCall {
                        address,
                        arguments: arguments_locations.to_vec(),
                        destination,
                        return_bits,
                        convention,
                        flushed: flushed.clone(),
                        reloaded: reloaded.clone(),
                        resume: self.length,
                    }),
                });
            }
            Instruction::ReturnIf {
                condition,
                ref stores,
            } => {
                let condition = self.predicate(&condition, registers)?;

                if stores.is_empty() {
                    self.jump_to_epilogue(jump_code(condition))?;
                } else {
                    let branch = self.branch(jump_code(condition))?;

                    self.cold.push(ColdPath {
                        branch,
                        stores: Self::cold_stores(stores, locations)?,
                        exit: ColdExit::Return,
                    });
                }
            }
            Instruction::JumpIf { condition, target } => {
                let condition = self.predicate(&condition, registers)?;
                self.jump(jump_code(condition), target)?;
            }
            Instruction::JumpIfMemory {
                size,
                condition,
                target,
                ..
            } => {
                if !matches!(condition, Condition::Eq | Condition::Ne) {
                    return Err(AssemblyError("unsupported memory comparison".into()));
                }

                self.flush()?;
                let offset = self.length;
                direct_access(
                    &mut self.code,
                    memory,
                    size,
                    registers[0],
                    PatchKind::Compare,
                )?;
                self.insert_patch_point(offset, size, registers[0], PatchKind::Compare)?;
                self.jump(jump_code(condition_code(condition)), target)?;
            }
            Instruction::Jump { target } => {
                self.jump(Code::Jmp_rel32_64, target)?;
            }
            Instruction::JumpIndirect { bits, .. } => {
                self.jump_indirect(register(0), bits, false)?;
            }
            Instruction::JumpReturn { bits, .. } => {
                self.jump_indirect(register(0), bits, true)?;
            }
            Instruction::PushReturn { address, .. } => {
                self.push_return(register(0), address)?;
            }
            Instruction::Return => {
                if self.remaining != 0 || !self.cold.is_empty() {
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
        if from.class() != to.class() {
            return Err(AssemblyError("register move class mismatch".into()));
        }

        let class = from.class();
        let from = self.register(from)?;
        let to = self.register(to)?;

        if from == to {
            return Ok(());
        }

        match class {
            RegisterClass::Integer => self.code.mov(GPR64[to], GPR64[from])?,
            RegisterClass::Float => self.code.movaps(XMM[to], XMM[from])?,
        }

        Ok(())
    }

    fn emit_spill(&mut self, from: PhysicalRegister, slot: SpillSlot) -> Result<(), AssemblyError> {
        let class = from.class();
        let from = self.register(from)?;
        let offset = self.spill_offset(slot)?;

        match class {
            RegisterClass::Integer => self.code.mov(qword_ptr(rsp + offset), GPR64[from])?,
            RegisterClass::Float => self.code.movups(xmmword_ptr(rsp + offset), XMM[from])?,
        }

        Ok(())
    }

    fn emit_reload(&mut self, slot: SpillSlot, to: PhysicalRegister) -> Result<(), AssemblyError> {
        let class = to.class();
        let to = self.register(to)?;
        let offset = self.spill_offset(slot)?;

        match class {
            RegisterClass::Integer => self.code.mov(GPR64[to], qword_ptr(rsp + offset))?,
            RegisterClass::Float => self.code.movups(XMM[to], xmmword_ptr(rsp + offset))?,
        }

        Ok(())
    }
}
