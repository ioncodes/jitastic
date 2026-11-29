use std::mem::offset_of;

use dynasmrt::DynamicLabel;
use jit_backend::link::{
    self as shared, DISPATCH_SLOTS, DispatchEntry, LinkEnvironment, LinkedCode, RETURN_SLOTS,
    Registers, Relocation, ReturnRing, RunContext,
};
use jit_backend::{
    AssemblyError, BinaryOperation, CarryOperation, Comparison, FlagValue, LinkedFeature,
    Operation, PatchKind, PatchSite, PinnedField, Predicate, Source, StateField, StateStore,
    StoreValue,
};
use jit_gir::{Condition, FlagCondition, FloatCondition, Opcode, Type};
use jit_mir::{
    Allocation, Edit, Emitter, Location, MachineFunction, PhysicalRegister, RegisterClass,
    RegisterSet, SpillSlot,
};
use jit_rt::MemoryAccessCallbacks;

use crate::asm::{self, Cond, Fp, Logical, NZCV, Ops, SP, ZR, asm, fsized, sized};
use crate::instruction::{argument_register, caller_saved};
use crate::link::{self, CONTEXT, MEMORY, RUN};
use crate::{Arm64, Instruction};

pub(crate) const SCRATCH: u8 = 16;
pub(crate) const SCRATCH2: u8 = 17;
const VSCRATCH: u8 = 31;

// Dispatch entries are read and written with one ldp or stp, which needs the
// tag first and the link right after it.
const _: () = assert!(offset_of!(DispatchEntry, tag) == 0 && offset_of!(DispatchEntry, link) == 8);

pub const ALLOCATABLE_REGISTERS: [PhysicalRegister; 43] = [
    PhysicalRegister::float(0),
    PhysicalRegister::float(1),
    PhysicalRegister::float(2),
    PhysicalRegister::float(3),
    PhysicalRegister::float(4),
    PhysicalRegister::float(5),
    PhysicalRegister::float(6),
    PhysicalRegister::float(7),
    PhysicalRegister::float(16),
    PhysicalRegister::float(17),
    PhysicalRegister::float(18),
    PhysicalRegister::float(19),
    PhysicalRegister::float(20),
    PhysicalRegister::float(21),
    PhysicalRegister::float(22),
    PhysicalRegister::float(23),
    PhysicalRegister::float(24),
    PhysicalRegister::float(25),
    PhysicalRegister::float(26),
    PhysicalRegister::float(27),
    PhysicalRegister::float(28),
    PhysicalRegister::float(29),
    PhysicalRegister::integer(0),
    PhysicalRegister::integer(1),
    PhysicalRegister::integer(2),
    PhysicalRegister::integer(3),
    PhysicalRegister::integer(4),
    PhysicalRegister::integer(5),
    PhysicalRegister::integer(6),
    PhysicalRegister::integer(7),
    PhysicalRegister::integer(8),
    PhysicalRegister::integer(9),
    PhysicalRegister::integer(10),
    PhysicalRegister::integer(11),
    PhysicalRegister::integer(12),
    PhysicalRegister::integer(13),
    PhysicalRegister::integer(14),
    PhysicalRegister::integer(15),
    PhysicalRegister::integer(24),
    PhysicalRegister::integer(25),
    PhysicalRegister::integer(26),
    PhysicalRegister::integer(27),
    PhysicalRegister::integer(28),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum StoreSource {
    Location(Location),
    Constant(u64),
}

struct ColdCall {
    address: usize,
    arguments: Vec<Location>,
    destination: Option<PhysicalRegister>,
    return_bits: u32,
    live: RegisterSet,
    flushed: Vec<PinnedField>,
    reloaded: Vec<PinnedField>,
    resume: DynamicLabel,
}

enum Right {
    Register(u8),
    Immediate(u64),
}

enum ColdExit {
    Return,
    Call(ColdCall),
    Jump(u64),
}

#[derive(Clone, Copy)]
enum Branch {
    Flags(Cond),
    Zero {
        register: u8,
        wide: bool,
        nonzero: bool,
    },
}

struct ColdPath {
    entry: DynamicLabel,
    stores: Vec<(StateField, StoreSource)>,
    exit: ColdExit,
}

struct Edge {
    at: usize,
    target: u64,
}

struct Assembler<'a, 'e> {
    ops: Ops,
    registers: &'a Registers<Arm64>,
    environment: Option<&'a mut LinkEnvironment<'e>>,
    spill_offsets: Vec<i64>,
    remaining: usize,
    linked: bool,
    epilogue: DynamicLabel,
    epilogue_used: bool,
    edges: Vec<Edge>,
    stubs: Vec<(u64, DynamicLabel)>,
    patch_sites: Vec<PatchSite>,
    cold: Vec<ColdPath>,
    scratch_constant: Option<u64>,
    literals: Vec<(DynamicLabel, u64)>,
    live: RegisterSet,
}

pub(crate) fn assemble(
    function: &MachineFunction<Instruction>,
    allocation: &Allocation,
    registers: &Registers<Arm64>,
    environment: Option<&mut LinkEnvironment<'_>>,
) -> Result<LinkedCode, AssemblyError> {
    let linked = environment.is_some();
    let spill_slots = allocation.spill_slots();

    let mut used: RegisterSet = [CONTEXT, MEMORY]
        .into_iter()
        .map(PhysicalRegister::integer)
        .collect();

    for field in &registers.fields {
        used.insert(field.register);
    }

    for index in 0..allocation.instruction_count() {
        for &register in allocation.registers(index) {
            if !registers.allocatable.contains(&register) {
                return Err(AssemblyError::ReservedRegister);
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

    let saved: Vec<u8> = if !linked {
        let clobbers = caller_saved();

        used.iter()
            .filter(|&register| {
                register.class() == RegisterClass::Integer && !clobbers.contains(register)
            })
            .map(PhysicalRegister::number)
            .collect()
    } else {
        Vec::new()
    };

    let mut spill_offsets = Vec::with_capacity(spill_slots.len());
    let mut spill_bytes = 0usize;

    for class in spill_slots {
        let size = match class {
            RegisterClass::Integer => 8,
            RegisterClass::Float => 16,
        };

        spill_bytes = spill_bytes.next_multiple_of(size);
        spill_offsets.push(spill_bytes as i64);
        spill_bytes += size;
    }

    if linked && spill_bytes > link::FRAME_SIZE as usize {
        return Err(AssemblyError::LinkedFrameOverflow);
    }

    let frame = spill_bytes.next_multiple_of(16) as u64;

    if !linked && frame >= 4096 {
        return Err(AssemblyError::StackProbe);
    }

    let mut ops = asm::new_ops();
    let epilogue = asm::label(&mut ops);

    let mut assembler = Assembler {
        ops,
        registers,
        environment,
        spill_offsets,
        remaining: function.instructions.len(),
        linked,
        epilogue,
        epilogue_used: false,
        edges: Vec::new(),
        stubs: Vec::new(),
        patch_sites: Vec::new(),
        cold: Vec::new(),
        scratch_constant: None,
        live: RegisterSet::empty(),
        literals: Vec::new(),
    };

    if !linked {
        let ops = &mut assembler.ops;

        asm!(ops
            ; stp x29, x30, [sp, -16]!
            ; mov x29, sp
        );

        for pair in saved.chunks(2) {
            let second = pair.get(1).copied().unwrap_or(ZR);
            asm!(ops; stp X(pair[0]), X(second), [sp, -16]!);
        }

        if frame != 0 {
            asm::addsub_imm(ops, true, true, false, SP, SP, frame);
        }

        asm!(ops
            ; mov X(CONTEXT), x0
            ; mov X(MEMORY), x1
        );

        for field in &registers.fields {
            link::load_field(ops, CONTEXT, field)?;
        }
    }

    jit_mir::emit(function, allocation, &mut assembler)?;

    assembler.emit_cold_paths()?;

    let returns = matches!(function.instructions.last(), Some(Instruction::Return));
    let Assembler {
        mut ops,
        epilogue_used,
        edges: pending,
        stubs,
        literals,
        patch_sites,
        environment,
        ..
    } = assembler;

    asm::bind(&mut ops, epilogue);

    if !linked {
        for field in &registers.fields {
            link::store_field(&mut ops, CONTEXT, field)?;
        }

        if frame != 0 {
            asm::addsub_imm(&mut ops, true, false, false, SP, SP, frame);
        }

        for pair in saved.chunks(2).rev() {
            let second = pair.get(1).copied().unwrap_or(ZR);
            asm!(ops; ldp X(pair[0]), X(second), [sp], 16);
        }

        asm!(ops
            ; ldp x29, x30, [sp], 16
            ; ret
        );
    } else if epilogue_used || returns {
        link::exit_stub(registers, &mut ops, None)?;
    }

    let linking = matches!(&environment, Some(environment) if environment.linking);
    let mut edges = Vec::with_capacity(pending.len());

    let mut unresolved = Vec::with_capacity(stubs.len());
    let tail = asm::label(&mut ops);

    for (index, &(target, stub)) in stubs.iter().enumerate() {
        asm::bind(&mut ops, stub);
        unresolved.push((target, asm::offset(&ops)));
        asm::mov_imm(&mut ops, true, SCRATCH, target);

        if index + 1 != stubs.len() {
            asm!(ops; b =>tail);
        }
    }

    if !stubs.is_empty() {
        asm::bind(&mut ops, tail);
        link::continue_with_scratch(registers, &mut ops)?;
    }

    if !literals.is_empty() {
        asm!(ops; .align 8);
    }

    for (label, value) in literals {
        asm!(ops; =>label; .u64 value);
    }

    if linking {
        for edge in pending {
            let (_, stub) = unresolved
                .iter()
                .find(|&&(target, _)| target == edge.target)
                .expect("every edge has a stub");

            edges.push(Relocation {
                displacement: edge.at,
                target: edge.target,
                unresolved: *stub,
            });
        }
    }

    Ok(LinkedCode {
        bytes: asm::finalize(ops)?,
        edges,
        patch_sites,
    })
}

const fn condition_code(condition: Condition) -> Cond {
    match condition {
        Condition::Eq => Cond::Eq,
        Condition::Ne => Cond::Ne,
        Condition::Ult => Cond::Lo,
        Condition::Ule => Cond::Ls,
        Condition::Ugt => Cond::Hi,
        Condition::Uge => Cond::Hs,
        Condition::Slt => Cond::Lt,
        Condition::Sle => Cond::Le,
        Condition::Sgt => Cond::Gt,
        Condition::Sge => Cond::Ge,
    }
}

const fn flag_code(condition: FlagCondition) -> Cond {
    match condition {
        FlagCondition::Zero => Cond::Eq,
        FlagCondition::NotZero => Cond::Ne,
        FlagCondition::Carry => Cond::Hs,
        FlagCondition::NotCarry => Cond::Lo,
        FlagCondition::Negative => Cond::Mi,
        FlagCondition::NotNegative => Cond::Pl,
        FlagCondition::Overflow => Cond::Vs,
        FlagCondition::NotOverflow => Cond::Vc,
        FlagCondition::Less => Cond::Lt,
        FlagCondition::GreaterEqual => Cond::Ge,
        FlagCondition::LessEqual => Cond::Le,
        FlagCondition::Greater => Cond::Gt,
    }
}

const fn float_code(condition: FloatCondition) -> Cond {
    match condition {
        FloatCondition::Eq => Cond::Eq,
        FloatCondition::Ne => Cond::Ne,
        FloatCondition::Lt => Cond::Mi,
        FloatCondition::Le => Cond::Ls,
        FloatCondition::Gt => Cond::Gt,
        FloatCondition::Ge => Cond::Ge,
        FloatCondition::Ordered => Cond::Vc,
        FloatCondition::Unordered => Cond::Vs,
    }
}

fn immediate_value(immediate: i32, wide: bool) -> u64 {
    if wide {
        immediate as i64 as u64
    } else {
        u64::from(immediate as u32)
    }
}

fn width(bits: u32, operation: Operation) -> Result<bool, AssemblyError> {
    match bits {
        32 => Ok(false),
        64 => Ok(true),
        _ => Err(AssemblyError::UnsupportedWidth(operation)),
    }
}

impl Assembler<'_, '_> {
    fn register(&self, register: PhysicalRegister) -> Result<u8, AssemblyError> {
        if !self.registers.allocatable.contains(&register) {
            return Err(AssemblyError::ReservedRegister);
        }

        Ok(register.number())
    }

    fn spill_offset(&self, slot: SpillSlot) -> Result<i64, AssemblyError> {
        self.spill_offsets
            .get(slot.index())
            .copied()
            .ok_or(AssemblyError::SpillSlotOutOfRange)
    }

    fn scratch_other_than(&self, target: u8, taken: Option<u8>) -> Result<u8, AssemblyError> {
        self.registers
            .allocatable
            .iter()
            .find(|register| {
                register.class() == RegisterClass::Integer
                    && register.number() != target
                    && Some(register.number()) != taken
            })
            .map(|register| register.number())
            .ok_or(AssemblyError::IndirectJumpScratch)
    }

    fn branch_to_epilogue(&mut self, condition: Option<Cond>) {
        self.epilogue_used = true;
        let epilogue = self.epilogue;

        match condition {
            Some(condition) => asm::b_cond(&mut self.ops, condition, epilogue),
            None => asm!(self.ops; b =>epilogue),
        }
    }

    fn jump_indirect(&mut self, target: u8, bits: u32, ring: bool) -> Result<(), AssemblyError> {
        let Some(environment) = self.environment.as_deref_mut() else {
            return Err(AssemblyError::RequiresLinking(LinkedFeature::IndirectJumps));
        };

        let run = RUN;
        let next = offset_of!(RunContext, next) as u32;
        let status = offset_of!(RunContext, status) as u32;
        let exit = offset_of!(RunContext, exit) as u32;
        let shift = environment.dispatch_shift;

        if environment.linking {
            let cell = environment.cells.allocate(environment.empty) as u64;
            let other = self.scratch_other_than(target, None)?;
            let another = if ring {
                self.scratch_other_than(target, Some(other))?
            } else {
                other
            };
            let entries = offset_of!(ReturnRing, entries) as i32;
            let dispatch = offset_of!(RunContext, dispatch) as u32;
            let ops = &mut self.ops;

            if ring {
                let miss = asm::label(ops);
                let ring = offset_of!(RunContext, ring) as u32;
                asm!(ops
                    ; ldr X(SCRATCH), [X(run), #ring]
                    ; ldr X(SCRATCH2), [X(SCRATCH)]
                    ; add X(other), X(SCRATCH), X(SCRATCH2), lsl 4
                    ; ldp X(other), X(another), [X(other), #entries]
                    ; cmp X(other), X(target)
                    ; b.ne =>miss
                    ; ldr X(other), [X(another)]
                    ; cbz X(other), =>miss
                    ; sub XSP(SCRATCH2), XSP(SCRATCH2), 1
                    ; and XSP(SCRATCH2), X(SCRATCH2), #RETURN_SLOTS as u64 - 1
                    ; str X(SCRATCH2), [X(SCRATCH)]
                    ; br X(other)
                    ; =>miss
                );
            }

            let tier2 = asm::label(ops);
            let leave = asm::label(ops);
            asm::mov_imm(ops, true, SCRATCH, cell);
            asm!(ops
                ; ldp X(SCRATCH2), X(other), [X(SCRATCH)]
                ; cmp X(SCRATCH2), X(target)
                ; b.ne =>tier2
                ; ldr X(SCRATCH2), [X(other)]
                ; cbz X(SCRATCH2), =>tier2
                ; br X(SCRATCH2)
                ; =>tier2
            );

            if shift != 0 {
                asm!(ops; lsr X(SCRATCH2), X(target), #shift);
            } else {
                asm!(ops; mov X(SCRATCH2), X(target));
            }

            if bits != 32 {
                asm!(ops; eor X(SCRATCH2), X(SCRATCH2), X(target), lsr #shared::KEY_MIX_SHIFT);
            }

            asm!(ops
                ; and XSP(SCRATCH2), X(SCRATCH2), #DISPATCH_SLOTS as u64 - 1
                ; ldr X(other), [X(run), #dispatch]
                ; add X(SCRATCH2), X(other), X(SCRATCH2), lsl 4
                ; ldp X(other), X(SCRATCH2), [X(SCRATCH2)]
                ; cmp X(other), X(target)
                ; b.ne =>leave
                ; stp X(target), X(SCRATCH2), [X(SCRATCH)]
                ; ldr X(SCRATCH2), [X(SCRATCH2)]
                ; cbz X(SCRATCH2), =>leave
                ; br X(SCRATCH2)
                ; =>leave
            );
        }

        asm!(self.ops
            ; str X(target), [X(run), #next]
            ; movz X(SCRATCH), #shared::CONTINUE as u32
            ; str X(SCRATCH), [X(run), #status]
            ; ldr X(SCRATCH), [X(run), #exit]
            ; br X(SCRATCH)
        );

        Ok(())
    }

    fn push_return(&mut self, scratch: u8, address: u64) -> Result<(), AssemblyError> {
        let Some(environment) = self.environment.as_deref_mut() else {
            return Err(AssemblyError::RequiresLinking(
                LinkedFeature::ReturnStackPushes,
            ));
        };

        if !environment.linking {
            return Ok(());
        }

        let cell = environment.links.entry(address).or_default().entry.as_ptr() as u64;
        let entries = offset_of!(ReturnRing, entries) as u32;
        let tag = entries + offset_of!(DispatchEntry, tag) as u32;
        let link = entries + offset_of!(DispatchEntry, link) as u32;
        let ring = offset_of!(RunContext, ring) as u32;
        let run = RUN;
        let literal = asm::label(&mut self.ops);
        self.literals.push((literal, cell));
        let ops = &mut self.ops;

        asm!(ops
            ; ldr X(scratch), [X(run), #ring]
            ; ldr X(SCRATCH2), [X(scratch)]
            ; add XSP(SCRATCH2), XSP(SCRATCH2), 1
            ; and XSP(SCRATCH2), X(SCRATCH2), #RETURN_SLOTS as u64 - 1
            ; str X(SCRATCH2), [X(scratch)]
            ; add X(SCRATCH2), X(scratch), X(SCRATCH2), lsl 4
        );
        asm::mov_imm(ops, true, SCRATCH, address);
        asm!(ops
            ; str X(SCRATCH), [X(SCRATCH2), #tag]
            ; ldr X(SCRATCH), =>literal
            ; str X(SCRATCH), [X(SCRATCH2), #link]
        );

        Ok(())
    }

    fn jump(&mut self, target: u64) -> Result<(), AssemblyError> {
        if !self.linked {
            return Err(AssemblyError::RequiresLinking(LinkedFeature::Jumps));
        }

        let stub = match self.stubs.iter().find(|&&(known, _)| known == target) {
            Some(&(_, stub)) => stub,
            None => {
                let stub = asm::label(&mut self.ops);
                self.stubs.push((target, stub));
                stub
            }
        };

        let at = asm::offset(&self.ops);
        asm!(self.ops; b =>stub);
        self.edges.push(Edge { at, target });

        Ok(())
    }

    fn jump_if(
        &mut self,
        branch: Branch,
        target: u64,
        stores: Vec<(StateField, StoreSource)>,
    ) -> Result<(), AssemblyError> {
        if !self.linked {
            return Err(AssemblyError::RequiresLinking(LinkedFeature::Jumps));
        }

        let looping = self
            .environment
            .as_deref()
            .is_some_and(|environment| environment.key == target);

        if looping {
            let skip = asm::label(&mut self.ops);

            let inverted = match branch {
                Branch::Flags(condition) => Branch::Flags(condition.invert()),
                Branch::Zero {
                    register,
                    wide,
                    nonzero,
                } => Branch::Zero {
                    register,
                    wide,
                    nonzero: !nonzero,
                },
            };

            self.branch(inverted, skip);
            self.scratch_constant = None;

            for (field, source) in stores {
                self.store_state(field, source)?;
            }

            self.scratch_constant = None;
            self.jump(target)?;
            asm::bind(&mut self.ops, skip);
            return Ok(());
        }

        self.cold_branch(branch, stores, ColdExit::Jump(target));

        Ok(())
    }

    fn cold_branch(
        &mut self,
        branch: Branch,
        stores: Vec<(StateField, StoreSource)>,
        exit: ColdExit,
    ) {
        let existing = self.cold.iter().find_map(|path| {
            let same_exit = match (&path.exit, &exit) {
                (ColdExit::Return, ColdExit::Return) => true,
                (ColdExit::Jump(known), ColdExit::Jump(target)) => known == target,
                _ => false,
            };

            (same_exit && path.stores == stores).then_some(path.entry)
        });

        let entry = existing.unwrap_or_else(|| asm::label(&mut self.ops));
        self.branch(branch, entry);

        if existing.is_none() {
            self.cold.push(ColdPath {
                entry,
                stores,
                exit,
            });
        }
    }

    fn branch(&mut self, branch: Branch, label: DynamicLabel) {
        match branch {
            Branch::Flags(condition) => asm::b_cond(&mut self.ops, condition, label),
            Branch::Zero {
                register,
                wide,
                nonzero: true,
            } => sized!(self.ops, wide; cbnz R(register), =>label),
            Branch::Zero {
                register,
                wide,
                nonzero: false,
            } => sized!(self.ops, wide; cbz R(register), =>label),
        }
    }

    fn branch_predicate(
        &mut self,
        predicate: &Predicate,
        registers: &[PhysicalRegister],
    ) -> Result<Branch, AssemblyError> {
        if let Predicate::Compare(comparison) = predicate {
            let zero_test = !comparison.reuse_flags
                && comparison.right == Source::Immediate(0)
                && matches!(comparison.condition, Condition::Eq | Condition::Ne);

            if zero_test {
                return Ok(Branch::Zero {
                    register: registers[0].number(),
                    wide: width(comparison.bits, Operation::Comparison)?,
                    nonzero: comparison.condition == Condition::Ne,
                });
            }
        }

        self.predicate(predicate, registers).map(Branch::Flags)
    }

    fn compare(
        &mut self,
        comparison: &Comparison,
        registers: &[PhysicalRegister],
    ) -> Result<(), AssemblyError> {
        if comparison.reuse_flags {
            return Ok(());
        }

        let wide = width(comparison.bits, Operation::Comparison)?;
        let left = registers[0].number();
        let ops = &mut self.ops;

        match comparison.right {
            Source::Immediate(immediate) => {
                let value = immediate_value(immediate, wide);
                let mask = if wide { u64::MAX } else { 0xffff_ffff };
                let negated = value.wrapping_neg() & mask;

                if value < 4096 {
                    sized!(ops, wide; cmp RSP(left), #value as u32);
                } else if negated != 0 && negated < 4096 {
                    sized!(ops, wide; cmn RSP(left), #negated as u32);
                } else {
                    asm::mov_imm(ops, wide, SCRATCH, value);
                    sized!(ops, wide; cmp R(left), R(SCRATCH));
                }
            }
            Source::Register(_) => {
                let right = registers[1].number();
                sized!(ops, wide; cmp R(left), R(right));
            }
        }

        Ok(())
    }

    fn predicate(
        &mut self,
        predicate: &Predicate,
        registers: &[PhysicalRegister],
    ) -> Result<Cond, AssemblyError> {
        match *predicate {
            Predicate::Compare(comparison) => {
                self.compare(&comparison, registers)?;
                Ok(condition_code(comparison.condition))
            }
            Predicate::Flags { value, condition } => {
                if let FlagValue::Saved(_) = value {
                    asm!(self.ops; msr NZCV, X(registers[0].number()));
                }

                Ok(flag_code(condition))
            }
        }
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
                    None => return Err(AssemblyError::MissingStoreLocation),
                },
            };

            resolved.push((store.field, source));
        }

        if locations.next().is_some() {
            return Err(AssemblyError::UnusedStoreLocation);
        }

        Ok(resolved)
    }

    fn store_state(&mut self, field: StateField, source: StoreSource) -> Result<(), AssemblyError> {
        let context = CONTEXT;

        match (field, source) {
            (StateField::Context(slot), source) => {
                let size = match slot.bits {
                    8 | 16 | 32 | 64 => slot.bits / 8,
                    _ => return Err(AssemblyError::UnsupportedWidth(Operation::StateStore)),
                };

                let offset = i64::from(slot.offset);

                let (register, float) = match source {
                    StoreSource::Constant(value) => {
                        let value = if size == 8 {
                            value
                        } else {
                            value & ((1 << slot.bits) - 1)
                        };

                        if value == 0 {
                            (ZR, false)
                        } else {
                            if self.scratch_constant != Some(value) {
                                asm::mov_imm(&mut self.ops, size == 8, SCRATCH, value);
                            }

                            self.scratch_constant = Some(value);
                            (SCRATCH, false)
                        }
                    }
                    StoreSource::Location(Location::Register(register)) => {
                        let float = register.class() == RegisterClass::Float;

                        if float && !matches!(size, 4 | 8) {
                            return Err(AssemblyError::UnsupportedWidth(
                                Operation::FloatStateStore,
                            ));
                        }

                        (self.register(register)?, float)
                    }
                    StoreSource::Location(Location::Spill(spill)) => {
                        let spill = self.spill_offset(spill)?;
                        asm::ldst(&mut self.ops, true, 8, SCRATCH, SP, spill);
                        self.scratch_constant = None;
                        (SCRATCH, false)
                    }
                };

                link::access(&mut self.ops, false, size, register, context, offset, float);
            }
            (StateField::Pinned(field), source) => {
                self.scratch_constant = None;
                let pinned = field.register.number();
                let wide = width(field.slot.bits, Operation::PinnedField)?;

                match source {
                    StoreSource::Constant(value) => {
                        asm::mov_imm(&mut self.ops, wide, pinned, value)
                    }
                    StoreSource::Location(Location::Register(register)) => {
                        let source = self.register(register)?;
                        sized!(self.ops, wide; mov R(pinned), R(source));
                    }
                    StoreSource::Location(Location::Spill(slot)) => {
                        let offset = self.spill_offset(slot)?;
                        let size = if wide { 8 } else { 4 };
                        asm::ldst(&mut self.ops, true, size, pinned, SP, offset);
                    }
                }
            }
        }

        Ok(())
    }

    fn cold_call(&mut self, call: ColdCall) -> Result<(), AssemblyError> {
        for field in &call.flushed {
            link::store_field(&mut self.ops, CONTEXT, field)?;
        }

        // Only caller saved registers that hold values live after the call
        // need to survive it. The destination is overwritten anyway. Register
        // arguments that sit in an argument register written before them are
        // saved too so they can be read back from the stack.
        let clobbers = caller_saved();
        let mut saved = call.live;

        for location in &call.arguments {
            if let Location::Register(register) = *location
                && register.class() == RegisterClass::Integer
                && usize::from(register.number()) <= call.arguments.len()
            {
                saved.insert(register);
            }
        }

        let (integers, floats): (Vec<_>, Vec<_>) = self
            .registers
            .allocatable
            .iter()
            .copied()
            .filter(|&register| {
                clobbers.contains(register)
                    && saved.contains(register)
                    && Some(register) != call.destination
            })
            .partition(|register| register.class() == RegisterClass::Integer);

        let float_base = (integers.len() * 8).next_multiple_of(16);
        let frame = (float_base + floats.len() * 16).next_multiple_of(16) as u64;
        let integer_offset = |index: usize| (index * 8) as u32;
        let float_offset = |index: usize| (float_base + index * 16) as u32;

        if frame != 0 {
            asm::addsub_imm(&mut self.ops, true, true, false, SP, SP, frame);
        }

        for (index, &register) in integers.iter().enumerate() {
            let register = self.register(register)?;
            asm!(self.ops; str X(register), [sp, #integer_offset(index)]);
        }

        for (index, &register) in floats.iter().enumerate() {
            let register = self.register(register)?;
            asm!(self.ops; str Q(register), [sp, #float_offset(index)]);
        }

        let first = argument_register(0).unwrap().number();
        asm!(self.ops; mov X(first), X(CONTEXT));

        for (index, &location) in call.arguments.iter().enumerate() {
            let Some(argument) = argument_register(index + 1) else {
                return Err(AssemblyError::TooManyHostArguments);
            };

            let argument = argument.number();

            match location {
                Location::Register(register) => {
                    match integers.iter().position(|&saved| saved == register) {
                        Some(saved) => {
                            asm!(self.ops; ldr X(argument), [sp, #integer_offset(saved)]);
                        }
                        None => {
                            let register = self.register(register)?;
                            asm!(self.ops; mov X(argument), X(register));
                        }
                    }
                }
                Location::Spill(slot) => {
                    let offset = frame as i64 + self.spill_offset(slot)?;
                    asm::ldst(&mut self.ops, true, 8, argument, SP, offset);
                }
            }
        }

        asm::mov_imm(&mut self.ops, true, SCRATCH, call.address as u64);
        asm!(self.ops; blr X(SCRATCH));

        if call.destination.is_some() {
            sized!(self.ops, call.return_bits != 32; mov R(SCRATCH2), R(0));
        }

        for (index, &register) in integers.iter().enumerate() {
            if call.live.contains(register) {
                let register = self.register(register)?;
                asm!(self.ops; ldr X(register), [sp, #integer_offset(index)]);
            }
        }

        for (index, &register) in floats.iter().enumerate() {
            let register = self.register(register)?;
            asm!(self.ops; ldr Q(register), [sp, #float_offset(index)]);
        }

        if frame != 0 {
            asm::addsub_imm(&mut self.ops, true, false, false, SP, SP, frame);
        }

        if let Some(destination) = call.destination {
            let destination = self.register(destination)?;
            asm!(self.ops; mov X(destination), X(SCRATCH2));
        }

        for field in &call.reloaded {
            link::load_field(&mut self.ops, CONTEXT, field)?;
        }

        let resume = call.resume;
        asm!(self.ops; b =>resume);

        Ok(())
    }

    fn emit_cold_paths(&mut self) -> Result<(), AssemblyError> {
        let mut paths = std::mem::take(&mut self.cold);
        paths.sort_by_key(|path| matches!(path.exit, ColdExit::Return));
        let count = paths.len();

        for (index, path) in paths.into_iter().enumerate() {
            asm::bind(&mut self.ops, path.entry);
            self.scratch_constant = None;

            for (field, source) in path.stores {
                self.store_state(field, source)?;
            }

            self.scratch_constant = None;

            match path.exit {
                ColdExit::Return if index + 1 == count => self.epilogue_used = true,
                ColdExit::Return => self.branch_to_epilogue(None),
                ColdExit::Call(call) => self.cold_call(call)?,
                ColdExit::Jump(target) => self.jump(target)?,
            }
        }

        Ok(())
    }

    fn call_memory(&mut self, size: u32, callback: usize) -> Result<(), AssemblyError> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(AssemblyError::InvalidSize(Operation::MemoryAccess));
        }

        let memory = MEMORY;
        let user = offset_of!(MemoryAccessCallbacks, user_context) as u32;
        let first = argument_register(0).unwrap().number();
        let third = argument_register(2).unwrap().number();

        asm!(self.ops
            ; ldr X(first), [X(memory), #user]
            ; movz W(third), #size
            ; ldr X(SCRATCH), [X(memory), #callback as u32]
            ; blr X(SCRATCH)
        );

        Ok(())
    }

    fn binary(
        &mut self,
        operation: BinaryOperation,
        bits: u32,
        output_flags: Option<FlagValue>,
        sets_zero: bool,
        right: Source,
        registers: &[PhysicalRegister],
    ) -> Result<(), AssemblyError> {
        let wide = width(bits, Operation::Arithmetic)?;
        let flags = output_flags.is_some() || sets_zero;
        let left = registers[0].number();

        let (right, destination_index) = match right {
            Source::Register(_) => (Right::Register(registers[1].number()), 2),
            Source::Immediate(immediate) => (Right::Immediate(immediate_value(immediate, wide)), 1),
        };

        let destination = registers[destination_index].number();
        let mask = if wide { u64::MAX } else { 0xffff_ffff };
        let ops = &mut self.ops;

        match operation {
            BinaryOperation::Add | BinaryOperation::Subtract => {
                let subtract = matches!(operation, BinaryOperation::Subtract);

                let right = match right {
                    Right::Register(right) => Some(right),
                    Right::Immediate(value) if asm::arithmetic_encodable(value) => {
                        asm::addsub_imm(ops, wide, subtract, flags, destination, left, value);
                        None
                    }
                    Right::Immediate(value)
                        if output_flags.is_none()
                            && asm::arithmetic_encodable(value.wrapping_neg() & mask) =>
                    {
                        let negated = value.wrapping_neg() & mask;
                        asm::addsub_imm(ops, wide, !subtract, flags, destination, left, negated);
                        None
                    }
                    Right::Immediate(value) => {
                        asm::mov_imm(ops, wide, SCRATCH, value);
                        Some(SCRATCH)
                    }
                };

                match (right, flags) {
                    (Some(right), true) if subtract => {
                        sized!(ops, wide; subs R(destination), R(left), R(right))
                    }
                    (Some(right), true) => {
                        sized!(ops, wide; adds R(destination), R(left), R(right))
                    }
                    (Some(right), false) if subtract => {
                        sized!(ops, wide; sub R(destination), R(left), R(right))
                    }
                    (Some(right), false) => {
                        sized!(ops, wide; add R(destination), R(left), R(right))
                    }
                    (None, _) => {}
                }
            }
            BinaryOperation::And | BinaryOperation::Or | BinaryOperation::Xor => {
                let logical = match operation {
                    BinaryOperation::And if flags => Logical::Ands,
                    BinaryOperation::And => Logical::And,
                    BinaryOperation::Or => Logical::Orr,
                    _ => Logical::Eor,
                };

                let right = match right {
                    Right::Register(right) => Some(right),
                    Right::Immediate(value) if logical == Logical::Eor && value == mask => {
                        sized!(ops, wide; mvn R(destination), R(left));
                        None
                    }
                    Right::Immediate(value)
                        if asm::logical_imm(ops, logical, wide, destination, left, value) =>
                    {
                        None
                    }
                    Right::Immediate(value) => {
                        asm::mov_imm(ops, wide, SCRATCH, value);
                        Some(SCRATCH)
                    }
                };

                match (right, logical) {
                    (Some(right), Logical::Ands) => {
                        sized!(ops, wide; ands R(destination), R(left), R(right))
                    }
                    (Some(right), Logical::And) => {
                        sized!(ops, wide; and R(destination), R(left), R(right))
                    }
                    (Some(right), Logical::Orr) => {
                        sized!(ops, wide; orr R(destination), R(left), R(right))
                    }
                    (Some(right), _) => sized!(ops, wide; eor R(destination), R(left), R(right)),
                    (None, _) => {}
                }

                if output_flags.is_some() && !matches!(logical, Logical::And | Logical::Ands) {
                    sized!(ops, wide; tst R(destination), R(destination));
                }
            }
            BinaryOperation::Multiply => {
                let right = match right {
                    Right::Register(right) => right,
                    Right::Immediate(value) => {
                        asm::mov_imm(ops, wide, SCRATCH, value);
                        SCRATCH
                    }
                };

                sized!(ops, wide; mul R(destination), R(left), R(right));
            }
            BinaryOperation::ShiftLeft
            | BinaryOperation::ShiftRightLogical
            | BinaryOperation::ShiftRightArithmetic
            | BinaryOperation::RotateRight => match right {
                Right::Register(count) => match operation {
                    BinaryOperation::ShiftLeft => {
                        sized!(ops, wide; lsl R(destination), R(left), R(count))
                    }
                    BinaryOperation::ShiftRightLogical => {
                        sized!(ops, wide; lsr R(destination), R(left), R(count))
                    }
                    BinaryOperation::ShiftRightArithmetic => {
                        sized!(ops, wide; asr R(destination), R(left), R(count))
                    }
                    _ => sized!(ops, wide; ror R(destination), R(left), R(count)),
                },
                Right::Immediate(count) => {
                    let count = (count % u64::from(bits)) as u32;

                    match operation {
                        BinaryOperation::ShiftLeft => {
                            sized!(ops, wide; lsl R(destination), R(left), #count)
                        }
                        BinaryOperation::ShiftRightLogical => {
                            sized!(ops, wide; lsr R(destination), R(left), #count)
                        }
                        BinaryOperation::ShiftRightArithmetic => {
                            sized!(ops, wide; asr R(destination), R(left), #count)
                        }
                        _ => sized!(ops, wide; ror R(destination), R(left), #count),
                    }
                }
            },
        }

        if let Some(FlagValue::Saved(_)) = output_flags {
            let flags = registers[destination_index + 1].number();
            asm!(ops; mrs X(flags), #NZCV);
        }

        Ok(())
    }

    fn shuffle(&mut self, lanes: [u32; 4], left: u8, right: u8, destination: u8) {
        let ops = &mut self.ops;
        let [a, b, c, d] = lanes;

        match lanes {
            [0, 1, 0, 1] => asm!(ops; zip1 V(destination).D2, V(left).D2, V(right).D2),
            [2, 3, 2, 3] => asm!(ops; zip2 V(destination).D2, V(left).D2, V(right).D2),
            [0, 2, 0, 2] => asm!(ops; uzp1 V(destination).S4, V(left).S4, V(right).S4),
            [1, 3, 1, 3] => asm!(ops; uzp2 V(destination).S4, V(left).S4, V(right).S4),
            [0, 1, _, _] if destination != right => {
                if destination != left {
                    asm!(ops; mov V(destination).B16, V(left).B16);
                }

                asm!(ops
                    ; mov V(destination).S[2], V(right).S[c]
                    ; mov V(destination).S[3], V(right).S[d]
                );
            }
            _ if destination != left && destination != right => asm!(ops
                ; mov V(destination).S[0], V(left).S[a]
                ; mov V(destination).S[1], V(left).S[b]
                ; mov V(destination).S[2], V(right).S[c]
                ; mov V(destination).S[3], V(right).S[d]
            ),
            _ => asm!(ops
                ; mov V(VSCRATCH).S[0], V(left).S[a]
                ; mov V(VSCRATCH).S[1], V(left).S[b]
                ; mov V(VSCRATCH).S[2], V(right).S[c]
                ; mov V(VSCRATCH).S[3], V(right).S[d]
                ; mov V(destination).B16, V(VSCRATCH).B16
            ),
        }
    }

    fn float_binary(
        &mut self,
        operation: Opcode,
        bits: u32,
        registers: &[PhysicalRegister],
    ) -> Result<(), AssemblyError> {
        let (left, right, destination) = (
            registers[0].number(),
            registers[1].number(),
            registers[2].number(),
        );
        let ops = &mut self.ops;

        if bits == 128 {
            match operation {
                Opcode::Fadd => asm!(ops; fadd V(destination).S4, V(left).S4, V(right).S4),
                Opcode::Fsub => asm!(ops; fsub V(destination).S4, V(left).S4, V(right).S4),
                Opcode::Fmul => asm!(ops; fmul V(destination).S4, V(left).S4, V(right).S4),
                Opcode::Fdiv => asm!(ops; fdiv V(destination).S4, V(left).S4, V(right).S4),
                Opcode::Fmin => asm!(ops
                    ; fcmgt V(VSCRATCH).S4, V(right).S4, V(left).S4
                    ; bsl V(VSCRATCH).B16, V(left).B16, V(right).B16
                    ; mov V(destination).B16, V(VSCRATCH).B16
                ),
                Opcode::Fmax => asm!(ops
                    ; fcmgt V(VSCRATCH).S4, V(left).S4, V(right).S4
                    ; bsl V(VSCRATCH).B16, V(left).B16, V(right).B16
                    ; mov V(destination).B16, V(VSCRATCH).B16
                ),
                _ => return Err(AssemblyError::UnsupportedFloatOperation),
            }

            return Ok(());
        }

        let fp =
            Fp::from_bits(bits).ok_or(AssemblyError::UnsupportedWidth(Operation::FloatingPoint))?;

        match operation {
            Opcode::Fadd => fsized!(ops, fp; fadd F(destination), F(left), F(right)),
            Opcode::Fsub => fsized!(ops, fp; fsub F(destination), F(left), F(right)),
            Opcode::Fmul => fsized!(ops, fp; fmul F(destination), F(left), F(right)),
            Opcode::Fdiv => fsized!(ops, fp; fdiv F(destination), F(left), F(right)),
            Opcode::Fmin => {
                fsized!(ops, fp; fcmp F(left), F(right));
                asm::fcsel(ops, fp, destination, left, right, Cond::Mi);
            }
            Opcode::Fmax => {
                fsized!(ops, fp; fcmp F(left), F(right));
                asm::fcsel(ops, fp, destination, left, right, Cond::Gt);
            }
            _ => return Err(AssemblyError::UnsupportedFloatOperation),
        }

        Ok(())
    }

    fn float_unary(
        &mut self,
        operation: Opcode,
        from: Type,
        to: Type,
        source: u8,
        destination: u8,
    ) -> Result<(), AssemblyError> {
        let ops = &mut self.ops;

        match (operation, from, to) {
            (Opcode::Bitcast, Type::I32, Type::F32) => asm!(ops; fmov S(destination), W(source)),
            (Opcode::Bitcast, Type::F32, Type::I32) => asm!(ops; fmov W(destination), S(source)),
            (Opcode::Bitcast, Type::I64, Type::F64) => asm!(ops; fmov D(destination), X(source)),
            (Opcode::Bitcast, Type::F64, Type::I64) => asm!(ops; fmov X(destination), D(source)),
            (Opcode::Fconvert, Type::F32, Type::F64) => asm!(ops; fcvt D(destination), S(source)),
            (Opcode::Fconvert, Type::F64, Type::F32) => asm!(ops; fcvt S(destination), D(source)),
            (Opcode::FfromSint, Type::I32, Type::F32) => {
                asm!(ops; scvtf S(destination), W(source))
            }
            (Opcode::FfromSint, Type::I32, Type::F64) => {
                asm!(ops; scvtf D(destination), W(source))
            }
            (Opcode::FtoSintSat, Type::F32, Type::I32) => {
                asm!(ops; fcvtzs W(destination), S(source))
            }
            (Opcode::FtoSintSat, Type::F64, Type::I32) => {
                asm!(ops; fcvtzs W(destination), D(source))
            }
            (Opcode::Fsqrt, Type::F32, Type::F32) => asm!(ops; fsqrt S(destination), S(source)),
            (Opcode::Fsqrt, Type::F64, Type::F64) => asm!(ops; fsqrt D(destination), D(source)),
            _ => {
                return Err(AssemblyError::UnsupportedFloatOperation);
            }
        }

        Ok(())
    }

    fn direct_access(
        &mut self,
        load: bool,
        size: u32,
        address: PhysicalRegister,
        value: PhysicalRegister,
    ) -> Result<(), AssemblyError> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(AssemblyError::InvalidSize(Operation::MemoryAccess));
        }

        let offset = asm::offset(&self.ops);
        let memory = MEMORY;

        asm::ldst_register(
            &mut self.ops,
            load,
            size,
            value.number(),
            memory,
            address.number(),
        );

        self.patch_sites.push(PatchSite {
            offset,
            continuation_offset: asm::offset(&self.ops),
            size,
            address_register: address,
            kind: if load {
                PatchKind::Load { destination: value }
            } else {
                PatchKind::Store { source: value }
            },
        });

        Ok(())
    }
}

impl Emitter<Instruction> for Assembler<'_, '_> {
    type Error = AssemblyError;

    fn live_registers(&mut self, live: RegisterSet) {
        self.live = live;
    }

    fn emit_instruction(
        &mut self,
        instruction: &Instruction,
        registers: &[PhysicalRegister],
        locations: &[Location],
    ) -> Result<(), AssemblyError> {
        self.remaining -= 1;

        let register = |index: usize| registers[index].number();
        let context = CONTEXT;

        match *instruction {
            Instruction::Divide { signed, bits, .. } => {
                let wide = width(bits, Operation::Division)?;
                let (dividend, divisor, destination) = (register(0), register(1), register(2));

                if signed {
                    sized!(self.ops, wide; sdiv R(destination), R(dividend), R(divisor));
                } else {
                    sized!(self.ops, wide; udiv R(destination), R(dividend), R(divisor));
                }
            }
            Instruction::FloatMultiplyAdd { bits, subtract, .. } => {
                let fp =
                    Fp::from_bits(bits).ok_or(AssemblyError::UnsupportedWidth(Operation::Fma))?;
                let (left, right, addend, destination) =
                    (register(0), register(1), register(2), register(3));

                if subtract {
                    fsized!(self.ops, fp; fnmsub F(destination), F(left), F(right), F(addend));
                } else {
                    fsized!(self.ops, fp; fmadd F(destination), F(left), F(right), F(addend));
                }
            }
            Instruction::FloatCompare {
                condition, bits, ..
            } => {
                let fp = Fp::from_bits(bits)
                    .ok_or(AssemblyError::UnsupportedWidth(Operation::FloatComparison))?;
                fsized!(self.ops, fp; fcmp F(register(0)), F(register(1)));
                asm::cset(&mut self.ops, register(2), float_code(condition));
            }
            Instruction::FloatUnary {
                operation,
                from,
                to,
                ..
            } => self.float_unary(operation, from, to, register(0), register(1))?,
            Instruction::FloatBinary {
                operation, bits, ..
            } => self.float_binary(operation, bits, registers)?,
            Instruction::Shuffle { selector, .. } => {
                let selector = u32::from(selector);
                let (left, right, destination) = (register(0), register(1), register(2));
                let lanes = [0, 2, 4, 6].map(|shift| (selector >> shift) & 3);
                self.shuffle(lanes, left, right, destination);
            }
            Instruction::ExtractLane { lane, .. } => {
                asm!(self.ops; dup S(register(1)), V(register(0)).S[u32::from(lane)]);
            }
            Instruction::LoadContext { bits, offset, .. }
            | Instruction::StoreContext { bits, offset, .. } => {
                let load = matches!(instruction, Instruction::LoadContext { .. });
                let float = registers[0].class() == RegisterClass::Float;

                let valid = if float {
                    matches!(bits, 32 | 64)
                } else {
                    matches!(bits, 8 | 16 | 32 | 64)
                };

                if !valid {
                    return Err(AssemblyError::UnsupportedWidth(Operation::ContextAccess));
                }

                let offset = i64::from(offset);
                link::access(
                    &mut self.ops,
                    load,
                    bits / 8,
                    register(0),
                    context,
                    offset,
                    float,
                );
            }
            Instruction::Constant { bits, value, .. } => {
                let wide = width(bits, Operation::Constant)?;
                asm::mov_imm(&mut self.ops, wide, register(0), value);
            }
            Instruction::ContextAddress { .. } => {
                asm!(self.ops; mov X(register(0)), X(context));
            }
            Instruction::ReadPinned { field, .. } => {
                let pinned = field.register.number();
                sized!(self.ops, field.slot.bits == 64; mov R(register(0)), R(pinned));
            }
            Instruction::WritePinned { field, .. } => {
                let pinned = field.register.number();
                sized!(self.ops, field.slot.bits == 64; mov R(pinned), R(register(0)));
            }
            Instruction::FlushPinned { field } => {
                link::store_field(&mut self.ops, context, &field)?;
            }
            Instruction::ReloadPinned { field } => {
                link::load_field(&mut self.ops, context, &field)?;
            }
            Instruction::Binary {
                operation,
                bits,
                output_flags,
                right,
                sets_zero,
                ..
            } => self.binary(operation, bits, output_flags, sets_zero, right, registers)?,
            Instruction::Carry {
                operation,
                bits,
                output_flags,
                right,
                ..
            } => {
                let wide = width(bits, Operation::Arithmetic)?;
                let left = register(0);

                let (right, carry) = match right {
                    Source::Immediate(immediate) => {
                        let value = immediate_value(immediate, wide);
                        asm::mov_imm(&mut self.ops, wide, SCRATCH, value);
                        (SCRATCH, 1)
                    }
                    Source::Register(_) => (register(1), 2),
                };

                let (carry, destination) = (register(carry), register(carry + 1));

                // Booleans are zero or one, so comparing against one sets the
                // host carry exactly when the carry input is set.
                asm!(self.ops; cmp WSP(carry), 1);

                if matches!(operation, CarryOperation::Subtract) {
                    sized!(self.ops, wide; sbcs R(destination), R(left), R(right));
                } else {
                    sized!(self.ops, wide; adcs R(destination), R(left), R(right));
                }

                if let Some(FlagValue::Saved(_)) = output_flags {
                    let flags = register(registers.len() - 1);
                    asm!(self.ops; mrs X(flags), #NZCV);
                }
            }
            Instruction::Compare { comparison, .. } => {
                self.compare(&comparison, registers)?;
                let destination = register(registers.len() - 1);
                asm::cset(
                    &mut self.ops,
                    destination,
                    condition_code(comparison.condition),
                );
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
                asm::cset(&mut self.ops, register(registers.len() - 1), condition);
            }
            Instruction::Select {
                bits, condition, ..
            } => {
                let condition = self.predicate(&condition, registers)?;
                let count = registers.len();
                let on_true = register(count - 3);
                let on_false = register(count - 2);
                let destination = register(count - 1);

                if registers[count - 1].class() != RegisterClass::Float {
                    let wide = width(bits, Operation::Select)?;
                    asm::csel(
                        &mut self.ops,
                        wide,
                        destination,
                        on_true,
                        on_false,
                        condition,
                    );
                } else if let Some(fp) = Fp::from_bits(bits) {
                    asm::fcsel(&mut self.ops, fp, destination, on_true, on_false, condition);
                } else {
                    let skip = asm::label(&mut self.ops);
                    asm!(self.ops; mov V(VSCRATCH).B16, V(on_false).B16);
                    asm::b_cond(&mut self.ops, condition.invert(), skip);
                    asm!(self.ops
                        ; mov V(VSCRATCH).B16, V(on_true).B16
                        ; =>skip
                        ; mov V(destination).B16, V(VSCRATCH).B16
                    );
                }
            }
            Instruction::LoadMemory { size, bits, .. }
            | Instruction::LoadDirect { size, bits, .. }
                if !matches!(bits, 32 | 64) || size * 8 > bits =>
            {
                return Err(AssemblyError::InvalidWidth(Operation::MemoryLoad));
            }
            Instruction::LoadMemory { size, .. } => {
                let read = offset_of!(MemoryAccessCallbacks, read);
                self.call_memory(size, read)?;
            }
            Instruction::StoreMemory { size, .. } => {
                let write = offset_of!(MemoryAccessCallbacks, write);
                self.call_memory(size, write)?;
            }
            Instruction::LoadDirect { size, .. } => {
                self.direct_access(true, size, registers[0], registers[1])?
            }
            Instruction::StoreDirect { size, .. } => {
                self.direct_access(false, size, registers[0], registers[1])?
            }
            Instruction::StoreDirectZero { size, .. } => {
                self.direct_access(false, size, registers[0], PhysicalRegister::integer(ZR))?
            }
            Instruction::ExtractBits {
                bits, lsb, width, ..
            } => {
                let (source, destination) = (register(0), register(1));
                let (lsb, width) = (u32::from(lsb), u32::from(width));
                sized!(self.ops, bits == 64; ubfx R(destination), R(source), #lsb, #width);
            }
            Instruction::InsertBits {
                bits, lsb, width, ..
            } => {
                let (value, destination) = (register(1), register(2));
                let (lsb, width) = (u32::from(lsb), u32::from(width));
                sized!(self.ops, bits == 64; bfi R(destination), R(value), #lsb, #width);
            }
            Instruction::StoreContextZero { bits, offset } => {
                if !matches!(bits, 8 | 16 | 32 | 64) {
                    return Err(AssemblyError::UnsupportedWidth(Operation::ContextAccess));
                }

                link::access(
                    &mut self.ops,
                    false,
                    bits / 8,
                    ZR,
                    CONTEXT,
                    i64::from(offset),
                    false,
                );
            }
            Instruction::LoadHost { size, offset, .. }
            | Instruction::StoreHost { size, offset, .. } => {
                let load = matches!(instruction, Instruction::LoadHost { .. });
                let float = registers[1].class() == RegisterClass::Float;

                let valid = if float {
                    matches!(size, 4 | 8 | 16)
                } else {
                    matches!(size, 1 | 2 | 4 | 8)
                };

                if !valid {
                    return Err(AssemblyError::InvalidSize(Operation::HostAccess));
                }

                let (address, value) = (register(0), register(1));
                let offset = i64::from(offset);
                link::access(&mut self.ops, load, size, value, address, offset, float);
            }
            Instruction::ByteSwap { size, .. } => {
                let (source, destination) = (register(0), register(1));

                match size {
                    1 => asm!(self.ops; uxtb W(destination), W(source)),
                    2 => asm!(self.ops
                        ; rev16 W(destination), W(source)
                        ; uxth W(destination), W(destination)
                    ),
                    4 => asm!(self.ops; rev W(destination), W(source)),
                    8 => asm!(self.ops; rev X(destination), X(source)),
                    _ => return Err(AssemblyError::InvalidSize(Operation::ByteSwap)),
                }
            }
            Instruction::ZeroExtend { bits, .. } => {
                let (source, destination) = (register(0), register(1));

                match bits {
                    8 => asm!(self.ops; uxtb W(destination), W(source)),
                    16 => asm!(self.ops; uxth W(destination), W(source)),
                    32 => asm!(self.ops; mov W(destination), W(source)),
                    _ => return Err(AssemblyError::InvalidWidth(Operation::ZeroExtension)),
                }
            }
            Instruction::SignExtend {
                bits,
                destination_bits,
                ..
            } => {
                let (source, destination) = (register(0), register(1));

                match (bits, destination_bits) {
                    (8, 32) => asm!(self.ops; sxtb W(destination), W(source)),
                    (16, 32) => asm!(self.ops; sxth W(destination), W(source)),
                    (8, 64) => asm!(self.ops; sxtb X(destination), W(source)),
                    (16, 64) => asm!(self.ops; sxth X(destination), W(source)),
                    (32, 64) => asm!(self.ops; sxtw X(destination), W(source)),
                    _ => return Err(AssemblyError::InvalidWidth(Operation::SignExtension)),
                }
            }
            Instruction::CountLeadingZeros { bits, .. } => {
                let wide = width(bits, Operation::Count)?;
                sized!(self.ops, wide; clz R(register(1)), R(register(0)));
            }
            Instruction::Call {
                address,
                return_bits,
                ..
            } => {
                if address == 0 || !matches!(return_bits, 0 | 32 | 64) {
                    return Err(AssemblyError::InvalidHostCall);
                }

                asm::mov_imm(&mut self.ops, true, SCRATCH, address as u64);
                asm!(self.ops; blr X(SCRATCH));

                if return_bits == 32 {
                    asm!(self.ops; mov w0, w0);
                }
            }
            Instruction::CallIf {
                condition,
                ref arguments,
                destination,
                address,
                return_bits,
                ref stores,
                ref flushed,
                ref reloaded,
                ..
            } => {
                if address == 0 || !matches!(return_bits, 0 | 32 | 64) {
                    return Err(AssemblyError::InvalidHostCall);
                }

                let condition = self.predicate(&condition, registers)?;
                let entry = asm::label(&mut self.ops);
                asm::b_cond(&mut self.ops, condition, entry);

                let destination = destination.map(|_| registers[registers.len() - 1]);

                if let Some(destination) = destination {
                    let destination = self.register(destination)?;
                    asm!(self.ops; movz W(destination), 0);
                }

                let resume = asm::label(&mut self.ops);
                asm::bind(&mut self.ops, resume);

                let (argument_locations, store_locations) = locations.split_at(arguments.len());

                self.cold.push(ColdPath {
                    entry,
                    stores: Self::cold_stores(stores, store_locations)?,
                    exit: ColdExit::Call(ColdCall {
                        address,
                        arguments: argument_locations.to_vec(),
                        destination,
                        return_bits,
                        live: self.live,
                        flushed: flushed.clone(),
                        reloaded: reloaded.clone(),
                        resume,
                    }),
                });
            }
            Instruction::ReturnIf {
                condition,
                ref stores,
            } => {
                let branch = self.branch_predicate(&condition, registers)?;

                if stores.is_empty() {
                    self.epilogue_used = true;
                    let epilogue = self.epilogue;
                    self.branch(branch, epilogue);
                } else {
                    let stores = Self::cold_stores(stores, locations)?;
                    self.cold_branch(branch, stores, ColdExit::Return);
                }
            }
            Instruction::JumpIf {
                condition,
                target,
                ref stores,
            } => {
                let branch = self.branch_predicate(&condition, registers)?;
                let stores = Self::cold_stores(stores, locations)?;
                self.jump_if(branch, target, stores)?;
            }
            Instruction::Jump { target } => self.jump(target)?,
            Instruction::JumpIndirect { bits, .. } => {
                self.jump_indirect(register(0), bits, false)?
            }
            Instruction::JumpReturn { bits, .. } => self.jump_indirect(register(0), bits, true)?,
            Instruction::PushReturn { address, .. } => self.push_return(register(0), address)?,
            Instruction::Return => {
                if self.remaining != 0 || !self.cold.is_empty() {
                    self.branch_to_epilogue(None);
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
            return Err(AssemblyError::RegisterClassMismatch);
        }

        let class = from.class();
        let from = self.register(from)?;
        let to = self.register(to)?;

        if from != to {
            match class {
                RegisterClass::Integer => asm!(self.ops; mov X(to), X(from)),
                RegisterClass::Float => asm!(self.ops; mov V(to).B16, V(from).B16),
            }
        }

        Ok(())
    }

    fn emit_spill(&mut self, from: PhysicalRegister, slot: SpillSlot) -> Result<(), AssemblyError> {
        let float = from.class() == RegisterClass::Float;
        let from = self.register(from)?;
        let offset = self.spill_offset(slot)? as u32;

        if float {
            asm!(self.ops; str Q(from), [sp, #offset]);
        } else {
            asm!(self.ops; str X(from), [sp, #offset]);
        }

        Ok(())
    }

    fn emit_reload(&mut self, slot: SpillSlot, to: PhysicalRegister) -> Result<(), AssemblyError> {
        let float = to.class() == RegisterClass::Float;
        let to = self.register(to)?;
        let offset = self.spill_offset(slot)? as u32;

        if float {
            asm!(self.ops; ldr Q(to), [sp, #offset]);
        } else {
            asm!(self.ops; ldr X(to), [sp, #offset]);
        }

        Ok(())
    }
}
