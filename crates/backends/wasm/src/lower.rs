use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::ops::{Deref, DerefMut};

use jit_gir::{
    Condition, Endian, FlagCondition, FloatCondition, Function, Guest, InstructionId, Opcode,
    SlotLayout, Type, Value,
};
use jit_rt::{MemoryAccessCallbacks, PageTable};
use wasm_encoder::{BlockType, Function as WasmFunction, InstructionSink, MemArg, ValType};

use crate::module::{BLOCK_SIGNATURE, MEMORY, Signatures, TABLE};

pub(crate) const CONTINUE: u32 = 0;
pub(crate) const EXIT: u32 = 1;
pub(crate) const DISPATCH_ENTRY_SHIFT: u32 = 4;
pub(crate) const DISPATCH_SLOT_OFFSET: u64 = 8;
pub(crate) const DISPATCH_SLOTS: usize = 4096;
pub(crate) const KEY_MIX_SHIFT: u32 = 32;

const STATE: u32 = 0;
const KEY: u32 = 1;
const ADDRESS: u32 = 2;
const ENTRY: u32 = 3;
const TARGET: u32 = 4;
const SCRATCH_LOCALS: [(u32, ValType); 2] = [(2, ValType::I32), (1, ValType::I64)];
const FIRST_VALUE_LOCAL: u32 = 5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowerError {
    pub instruction: usize,
    pub message: String,
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "wasm lowering error at instruction {}: {}",
            self.instruction, self.message
        )
    }
}

impl std::error::Error for LowerError {}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Access {
    None,
    Callbacks(MemoryAccessCallbacks),
    Direct(u32),
    PageTable {
        callbacks: MemoryAccessCallbacks,
        loads: PageTable,
        stores: PageTable,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Linkage {
    pub status: u32,
    pub dispatch: u32,
    pub dispatch_shift: u32,
    pub linking: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagProducer {
    Add,
    AddCarry,
    Subtract,
    SubtractCarry,
    Logical,
}

pub(crate) struct Lowerer {
    access: Access,
    linkage: Linkage,
    signatures: Signatures,
    locals: Vec<Option<u32>>,
    last_use: Vec<Cell<usize>>,
    uses: Vec<Cell<u32>>,
    single_use: Vec<bool>,
    declared: Vec<ValType>,
    live: Vec<bool>,
    pending: Vec<(usize, Value)>,
    pending_condition: Option<Value>,
    successors: Vec<u64>,
    current: usize,
}

struct Sink<'a> {
    instructions: InstructionSink<'a>,
    deferred: Option<(usize, u32)>,
}

impl<'a> Deref for Sink<'a> {
    type Target = InstructionSink<'a>;

    fn deref(&self) -> &Self::Target {
        &self.instructions
    }
}

impl DerefMut for Sink<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        if let Some((_, local)) = self.deferred.take() {
            self.instructions.local_set(local);
        }

        &mut self.instructions
    }
}

fn value_type(ty: Type) -> Option<ValType> {
    match ty {
        Type::Bool | Type::I32 => Some(ValType::I32),
        Type::I64 => Some(ValType::I64),
        Type::F32 => Some(ValType::F32),
        Type::F64 => Some(ValType::F64),
        Type::F32X4 => Some(ValType::V128),
        _ => None,
    }
}

fn memory_argument(offset: u64) -> MemArg {
    MemArg {
        offset,
        align: 0,
        memory_index: MEMORY,
    }
}

fn swap_vector(sink: &mut InstructionSink<'_>, size: u32) {
    let mut lanes = [16; 16];

    for index in 0..size {
        lanes[index as usize] = (size - 1 - index) as u8;
    }

    sink.v128_const(0);
    sink.i8x16_shuffle(lanes);
}

fn host_address(function: &Function, address: Value) -> (Value, i32) {
    let Value::Result(_) = address else {
        return (address, 0);
    };

    let instruction = function.instruction(address);

    if instruction.opcode != Opcode::Iadd {
        return (address, 0);
    }

    let [left, right, _] = instruction.args;
    let displacement = |value| {
        function
            .const_value(value)
            .and_then(|constant| i32::try_from(constant as i64).ok())
    };

    match (displacement(right), displacement(left)) {
        (Some(offset), _) => (left, offset),
        (None, Some(offset)) => (right, offset),
        (None, None) => (address, 0),
    }
}

fn integer(sink: &mut InstructionSink<'_>, opcode: Opcode, wide: bool) {
    match (opcode, wide) {
        (Opcode::Iadd, false) => sink.i32_add(),
        (Opcode::Iadd, true) => sink.i64_add(),
        (Opcode::Isub, false) => sink.i32_sub(),
        (Opcode::Isub, true) => sink.i64_sub(),
        (Opcode::Imul, false) => sink.i32_mul(),
        (Opcode::Imul, true) => sink.i64_mul(),
        (Opcode::Udiv, false) => sink.i32_div_u(),
        (Opcode::Udiv, true) => sink.i64_div_u(),
        (Opcode::Sdiv, false) => sink.i32_div_s(),
        (Opcode::Sdiv, true) => sink.i64_div_s(),
        (Opcode::Band, false) => sink.i32_and(),
        (Opcode::Band, true) => sink.i64_and(),
        (Opcode::Bor, false) => sink.i32_or(),
        (Opcode::Bor, true) => sink.i64_or(),
        (Opcode::Bxor, false) => sink.i32_xor(),
        (Opcode::Bxor, true) => sink.i64_xor(),
        (Opcode::Shl, false) => sink.i32_shl(),
        (Opcode::Shl, true) => sink.i64_shl(),
        (Opcode::Lshr, false) => sink.i32_shr_u(),
        (Opcode::Lshr, true) => sink.i64_shr_u(),
        (Opcode::Ashr, false) => sink.i32_shr_s(),
        (Opcode::Ashr, true) => sink.i64_shr_s(),
        (Opcode::Rotr, false) => sink.i32_rotr(),
        (Opcode::Rotr, true) => sink.i64_rotr(),
        _ => unreachable!("{opcode} is not an integer operation"),
    };
}

fn compare(sink: &mut InstructionSink<'_>, condition: Condition, wide: bool) {
    match (condition, wide) {
        (Condition::Eq, false) => sink.i32_eq(),
        (Condition::Eq, true) => sink.i64_eq(),
        (Condition::Ne, false) => sink.i32_ne(),
        (Condition::Ne, true) => sink.i64_ne(),
        (Condition::Ult, false) => sink.i32_lt_u(),
        (Condition::Ult, true) => sink.i64_lt_u(),
        (Condition::Ule, false) => sink.i32_le_u(),
        (Condition::Ule, true) => sink.i64_le_u(),
        (Condition::Ugt, false) => sink.i32_gt_u(),
        (Condition::Ugt, true) => sink.i64_gt_u(),
        (Condition::Uge, false) => sink.i32_ge_u(),
        (Condition::Uge, true) => sink.i64_ge_u(),
        (Condition::Slt, false) => sink.i32_lt_s(),
        (Condition::Slt, true) => sink.i64_lt_s(),
        (Condition::Sle, false) => sink.i32_le_s(),
        (Condition::Sle, true) => sink.i64_le_s(),
        (Condition::Sgt, false) => sink.i32_gt_s(),
        (Condition::Sgt, true) => sink.i64_gt_s(),
        (Condition::Sge, false) => sink.i32_ge_s(),
        (Condition::Sge, true) => sink.i64_ge_s(),
    };
}

fn zero(sink: &mut InstructionSink<'_>, wide: bool) {
    if wide {
        sink.i64_const(0);
    } else {
        sink.i32_const(0);
    }
}

fn load_typed(sink: &mut InstructionSink<'_>, ty: Type, size: u32, argument: MemArg) -> bool {
    match (ty, size) {
        (Type::Bool | Type::I32, 1) => sink.i32_load8_u(argument),
        (Type::I32, 2) => sink.i32_load16_u(argument),
        (Type::I32, 4) => sink.i32_load(argument),
        (Type::I64, 1) => sink.i64_load8_u(argument),
        (Type::I64, 2) => sink.i64_load16_u(argument),
        (Type::I64, 4) => sink.i64_load32_u(argument),
        (Type::I64, 8) => sink.i64_load(argument),
        (Type::F32, 4) => sink.f32_load(argument),
        (Type::F64, 8) => sink.f64_load(argument),
        (Type::F32X4, 8) => sink.v128_load64_zero(argument),
        (Type::F32X4, 16) => sink.v128_load(argument),
        _ => return false,
    };

    true
}

fn store_typed(sink: &mut InstructionSink<'_>, ty: Type, size: u32, argument: MemArg) -> bool {
    match (ty, size) {
        (Type::Bool | Type::I32, 1) => sink.i32_store8(argument),
        (Type::I32, 2) => sink.i32_store16(argument),
        (Type::I32, 4) => sink.i32_store(argument),
        (Type::I64, 1) => sink.i64_store8(argument),
        (Type::I64, 2) => sink.i64_store16(argument),
        (Type::I64, 4) => sink.i64_store32(argument),
        (Type::I64, 8) => sink.i64_store(argument),
        (Type::F32, 4) => sink.f32_store(argument),
        (Type::F64, 8) => sink.f64_store(argument),
        (Type::F32X4, 8) => sink.v128_store64_lane(argument, 0),
        (Type::F32X4, 16) => sink.v128_store(argument),
        _ => return false,
    };

    true
}

fn swap_register(sink: &mut InstructionSink<'_>, size: u32, wide: bool) {
    if size == 1 {
        if wide {
            sink.i64_const(u8::MAX.into());
            sink.i64_and();
        } else {
            sink.i32_const(u8::MAX.into());
            sink.i32_and();
        }

        return;
    }

    if wide {
        sink.i64x2_splat();
    } else {
        sink.i32x4_splat();
    }

    swap_vector(sink, size);

    if wide {
        sink.i64x2_extract_lane(0);
    } else {
        sink.i32x4_extract_lane(0);
    }
}

impl Lowerer {
    pub fn new(access: Access, linkage: Linkage) -> Self {
        Self {
            access,
            linkage,
            signatures: Signatures::default(),
            locals: Vec::new(),
            last_use: Vec::new(),
            uses: Vec::new(),
            single_use: Vec::new(),
            declared: Vec::new(),
            live: Vec::new(),
            pending: Vec::new(),
            pending_condition: None,
            successors: Vec::new(),
            current: 0,
        }
    }

    pub fn signatures(&self) -> &Signatures {
        &self.signatures
    }

    pub fn successors(&self) -> &[u64] {
        &self.successors
    }

    fn error(&self, message: impl Into<String>) -> LowerError {
        LowerError {
            instruction: self.current,
            message: message.into(),
        }
    }

    fn local(&self, value: Value) -> Result<u32, LowerError> {
        if matches!(value, Value::Flags(_)) {
            return Err(self.error(format!("{value} cannot be used as a value")));
        }

        if value.index() >= self.current {
            return Err(self.error(format!("{value} is not defined before use")));
        }

        let local = self
            .locals
            .get(value.index())
            .copied()
            .flatten()
            .ok_or_else(|| self.error(format!("{value} is not defined before use")))?;

        if let Some(last_use) = self.last_use.get(value.index()) {
            last_use.set(self.current);
        }

        if let Some(uses) = self.uses.get(value.index()) {
            uses.set(uses.get() + 1);
        }

        Ok(local)
    }

    fn push(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        value: Value,
    ) -> Result<(), LowerError> {
        if let Some(constant) = function.const_value(value) {
            match function.value_type(value) {
                Type::I64 => sink.i64_const(constant as i64),
                _ => sink.i32_const(constant as u32 as i32),
            };

            return Ok(());
        }

        let local = self.local(value)?;

        if sink.deferred == Some((value.index(), local)) && self.single_use[value.index()] {
            sink.deferred = None;

            return Ok(());
        }

        sink.local_get(local);

        Ok(())
    }

    fn define(&self, sink: &mut Sink<'_>, index: usize) -> Result<(), LowerError> {
        let local = self.locals[index].ok_or_else(|| self.error("result has no local"))?;
        sink.deref_mut();
        sink.deferred = Some((index, local));

        Ok(())
    }

    fn load_state(&self, sink: &mut Sink<'_>, slot: &SlotLayout) -> Result<(), LowerError> {
        sink.local_get(STATE);

        if !load_typed(
            sink,
            slot.ty,
            slot.size,
            memory_argument(slot.offset.into()),
        ) {
            return Err(self.error(format!("unsupported state slot {}", slot.name)));
        }

        Ok(())
    }

    fn store_state(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        slot: &SlotLayout,
        value: Value,
    ) -> Result<(), LowerError> {
        if function.value_type(value) != slot.ty {
            return Err(self.error("state store type mismatch"));
        }

        sink.local_get(STATE);
        self.push(sink, function, value)?;

        if !store_typed(
            sink,
            slot.ty,
            slot.size,
            memory_argument(slot.offset.into()),
        ) {
            return Err(self.error(format!("unsupported state slot {}", slot.name)));
        }

        Ok(())
    }

    fn take_stores(
        &mut self,
        sink: &mut Sink<'_>,
        function: &Function,
        guest: &Guest,
        condition: Value,
    ) -> Result<(), LowerError> {
        if !self.pending.is_empty() && self.pending_condition != Some(condition) {
            return Err(
                self.error("set_state_if condition differs from its conditional instruction")
            );
        }

        self.pending_condition = None;

        for (slot, value) in std::mem::take(&mut self.pending) {
            let slot = &guest.layout.slots[slot];
            self.store_state(sink, function, slot, value)?;
        }

        Ok(())
    }

    fn exit(&self, sink: &mut Sink<'_>) {
        sink.i32_const(self.linkage.status as i32);
        sink.i32_const(EXIT as i32);
        sink.i32_store(memory_argument(0));
        sink.local_get(KEY);
        sink.return_();
    }

    fn jump(
        &mut self,
        sink: &mut Sink<'_>,
        links: &HashMap<u64, u32>,
        target: u64,
    ) -> Result<(), LowerError> {
        if !self.successors.contains(&target) {
            self.successors.push(target);
        }

        if !self.linkage.linking {
            sink.i64_const(target as i64);
            sink.return_();

            return Ok(());
        }

        let slot = *links
            .get(&target)
            .ok_or_else(|| self.error(format!("jump target 0x{target:x} has no link slot")))?;

        sink.local_get(STATE);
        sink.i64_const(target as i64);
        sink.i32_const(slot as i32);
        sink.return_call_indirect(TABLE, BLOCK_SIGNATURE);

        Ok(())
    }

    fn jump_indirect(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        target: Value,
    ) -> Result<(), LowerError> {
        self.push_address(sink, function, target, true)?;
        sink.local_set(TARGET);

        if self.linkage.linking {
            let dispatch = u64::from(self.linkage.dispatch);

            sink.local_get(TARGET);
            sink.i64_const(self.linkage.dispatch_shift.into());
            sink.i64_shr_u();
            sink.local_get(TARGET);
            sink.i64_const(KEY_MIX_SHIFT.into());
            sink.i64_shr_u();
            sink.i64_xor();
            sink.i32_wrap_i64();
            sink.i32_const(DISPATCH_SLOTS as i32 - 1);
            sink.i32_and();
            sink.i32_const(DISPATCH_ENTRY_SHIFT as i32);
            sink.i32_shl();
            sink.local_tee(ENTRY);
            sink.i64_load(memory_argument(dispatch));
            sink.local_get(TARGET);
            sink.i64_eq();
            sink.if_(BlockType::Empty);
            sink.local_get(STATE);
            sink.local_get(TARGET);
            sink.local_get(ENTRY);
            sink.i32_load(memory_argument(dispatch + DISPATCH_SLOT_OFFSET));
            sink.return_call_indirect(TABLE, BLOCK_SIGNATURE);
            sink.end();
        }

        sink.local_get(TARGET);
        sink.return_();

        Ok(())
    }

    fn push_address(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        address: Value,
        wide: bool,
    ) -> Result<(), LowerError> {
        self.push(sink, function, address)?;

        match (function.value_type(address), wide) {
            (Type::I32, false) | (Type::I64, true) => {}
            (Type::I64, false) => {
                sink.i32_wrap_i64();
            }
            (Type::I32, true) => {
                sink.i64_extend_i32_u();
            }
            _ => return Err(self.error("unsupported address type")),
        }

        Ok(())
    }

    fn load_direct(
        &self,
        sink: &mut Sink<'_>,
        offset: u64,
        size: u32,
        wide: bool,
        swap: bool,
    ) -> Result<(), LowerError> {
        let argument = memory_argument(offset);

        if swap {
            match size {
                2 => sink.v128_load16_splat(argument),
                4 => sink.v128_load32_zero(argument),
                _ => sink.v128_load64_zero(argument),
            };

            swap_vector(sink, size);

            if wide {
                sink.i64x2_extract_lane(0);
            } else {
                sink.i32x4_extract_lane(0);
            }

            return Ok(());
        }

        let ty = if wide { Type::I64 } else { Type::I32 };

        if !load_typed(sink, ty, size, argument) {
            return Err(self.error("invalid memory access size"));
        }

        Ok(())
    }

    fn store_direct(
        &self,
        sink: &mut Sink<'_>,
        offset: u64,
        size: u32,
        wide: bool,
        swap: bool,
    ) -> Result<(), LowerError> {
        let argument = memory_argument(offset);

        if swap {
            if wide {
                sink.i64x2_splat();
            } else {
                sink.i32x4_splat();
            }

            swap_vector(sink, size);

            match size {
                2 => sink.v128_store16_lane(argument, 0),
                4 => sink.v128_store32_lane(argument, 0),
                _ => sink.v128_store64_lane(argument, 0),
            };

            return Ok(());
        }

        let ty = if wide { Type::I64 } else { Type::I32 };

        if !store_typed(sink, ty, size, argument) {
            return Err(self.error("invalid memory access size"));
        }

        Ok(())
    }

    fn page_entry(
        &self,
        sink: &mut Sink<'_>,
        table: PageTable,
        size: u32,
    ) -> Result<u32, LowerError> {
        if table.shift >= u32::BITS {
            return Err(self.error("page table shift exceeds the guest address width"));
        }

        let page_mask = (1u32 << table.shift).wrapping_sub(1);
        let scale = size_of::<usize>().trailing_zeros();

        sink.local_get(ADDRESS);
        sink.i32_const(table.shift as i32);
        sink.i32_shr_u();
        sink.i32_const(scale as i32);
        sink.i32_shl();
        sink.i32_load(memory_argument(table.base as u64));
        sink.local_tee(ENTRY);

        if size > 1 {
            sink.i32_const(0);
            sink.i32_ne();
            sink.local_get(ADDRESS);
            sink.i32_const(page_mask as i32);
            sink.i32_and();
            sink.i32_const(page_mask.wrapping_sub(size - 1) as i32);
            sink.i32_le_u();
            sink.i32_and();
        }

        Ok(page_mask)
    }

    fn page_address(&self, sink: &mut Sink<'_>, page_mask: u32) {
        sink.local_get(ENTRY);
        sink.local_get(ADDRESS);
        sink.i32_const(page_mask as i32);
        sink.i32_and();
        sink.i32_add();
    }

    fn read_callback(
        &mut self,
        sink: &mut Sink<'_>,
        function: &Function,
        callbacks: MemoryAccessCallbacks,
        address: Value,
        size: u32,
        wide: bool,
    ) -> Result<(), LowerError> {
        let signature = self
            .signatures
            .index(&[ValType::I32, ValType::I64, ValType::I32], &[ValType::I64]);

        sink.i32_const(callbacks.user_context as usize as i32);
        self.push_address(sink, function, address, true)?;
        sink.i32_const(size as i32);
        sink.i32_const(callbacks.read as usize as i32);
        sink.call_indirect(TABLE, signature);

        if !wide {
            sink.i32_wrap_i64();
        }

        Ok(())
    }

    fn write_callback(
        &mut self,
        sink: &mut Sink<'_>,
        function: &Function,
        callbacks: MemoryAccessCallbacks,
        address: Value,
        size: u32,
        value: Value,
    ) -> Result<(), LowerError> {
        let signature = self.signatures.index(
            &[ValType::I32, ValType::I64, ValType::I32, ValType::I64],
            &[],
        );

        sink.i32_const(callbacks.user_context as usize as i32);
        self.push_address(sink, function, address, true)?;
        sink.i32_const(size as i32);
        self.push(sink, function, value)?;

        if function.value_type(value) != Type::I64 {
            sink.i64_extend_i32_u();
        }

        sink.i32_const(callbacks.write as usize as i32);
        sink.call_indirect(TABLE, signature);

        Ok(())
    }

    fn load(
        &mut self,
        sink: &mut Sink<'_>,
        function: &Function,
        guest: &Guest,
        index: usize,
        address: Value,
        size: u32,
    ) -> Result<(), LowerError> {
        let Some(memory) = guest.memory else {
            return Err(self.error("guest memory is not configured"));
        };

        let ty = function.instructions[index].ty;

        if !matches!(ty, Type::I32 | Type::I64) || !ty.is_valid_access_size(size) {
            return Err(self.error("invalid memory access size"));
        }

        let wide = ty == Type::I64;
        let swap = memory.endian == Endian::Big && size > 1;

        match self.access {
            Access::None => return Err(self.error("guest memory is not configured")),
            Access::Callbacks(callbacks) => {
                self.read_callback(sink, function, callbacks, address, size, wide)?;
            }
            Access::Direct(base) => {
                self.push_address(sink, function, address, false)?;
                self.load_direct(sink, base.into(), size, wide, swap)?;
            }
            Access::PageTable {
                callbacks, loads, ..
            } => {
                let result = if wide { ValType::I64 } else { ValType::I32 };

                self.push_address(sink, function, address, false)?;
                sink.local_set(ADDRESS);

                let page_mask = self.page_entry(sink, loads, size)?;

                sink.if_(BlockType::Result(result));
                self.page_address(sink, page_mask);
                self.load_direct(sink, 0, size, wide, swap)?;
                sink.else_();
                self.read_callback(sink, function, callbacks, address, size, wide)?;
                sink.end();
            }
        }

        self.define(sink, index)
    }

    fn store(
        &mut self,
        sink: &mut Sink<'_>,
        function: &Function,
        guest: &Guest,
        [address, value]: [Value; 2],
        size: u32,
    ) -> Result<(), LowerError> {
        let Some(memory) = guest.memory else {
            return Err(self.error("guest memory is not configured"));
        };

        let ty = function.value_type(value);

        if !matches!(ty, Type::I32 | Type::I64) || !ty.is_valid_access_size(size) {
            return Err(self.error("invalid memory access size"));
        }

        let wide = ty == Type::I64;
        let swap = memory.endian == Endian::Big && size > 1;

        match self.access {
            Access::None => return Err(self.error("guest memory is not configured")),
            Access::Callbacks(callbacks) => {
                self.write_callback(sink, function, callbacks, address, size, value)?;
            }
            Access::Direct(base) => {
                self.push_address(sink, function, address, false)?;
                self.push(sink, function, value)?;
                self.store_direct(sink, base.into(), size, wide, swap)?;
            }
            Access::PageTable {
                callbacks, stores, ..
            } => {
                self.push_address(sink, function, address, false)?;
                sink.local_set(ADDRESS);

                let page_mask = self.page_entry(sink, stores, size)?;

                sink.if_(BlockType::Empty);
                self.page_address(sink, page_mask);
                self.push(sink, function, value)?;
                self.store_direct(sink, 0, size, wide, swap)?;
                sink.else_();
                self.write_callback(sink, function, callbacks, address, size, value)?;
                sink.end();
            }
        }

        Ok(())
    }

    fn host_base(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        address: Value,
    ) -> Result<u64, LowerError> {
        if function.value_type(address) != Type::I64 {
            return Err(self.error("invalid host memory access"));
        }

        let (base, offset) = host_address(function, address);

        self.push(sink, function, base)?;
        sink.i32_wrap_i64();

        if offset >= 0 {
            return Ok(offset as u64);
        }

        sink.i32_const(offset);
        sink.i32_add();

        Ok(0)
    }

    fn load_host(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let offset = self.host_base(sink, function, instruction.args[0])?;

        if !load_typed(
            sink,
            instruction.ty,
            instruction.imm,
            memory_argument(offset),
        ) {
            return Err(self.error("invalid host memory access"));
        }

        self.define(sink, index)
    }

    fn store_host(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let [address, value, _] = instruction.args;
        let offset = self.host_base(sink, function, address)?;
        let ty = function.value_type(value);

        self.push(sink, function, value)?;

        if !store_typed(sink, ty, instruction.imm, memory_argument(offset)) {
            return Err(self.error("invalid host memory access"));
        }

        Ok(())
    }

    fn call(
        &mut self,
        sink: &mut Sink<'_>,
        function: &Function,
        guest: &Guest,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let call = function
            .calls
            .get(instruction.imm as usize)
            .ok_or_else(|| self.error("call index out of range"))?;
        let target = guest
            .host_functions
            .get(call.function)
            .ok_or_else(|| self.error("unknown host function"))?;
        let arguments = function
            .call_args(call)
            .ok_or_else(|| self.error("call arguments out of range"))?;

        if arguments.len() != target.parameters.len() || instruction.ty != target.return_type {
            return Err(self.error("host call signature mismatch"));
        }

        let mut parameters = vec![ValType::I32];

        for (&argument, &ty) in arguments.iter().zip(&target.parameters) {
            if !matches!(ty, Type::I32 | Type::I64) || function.value_type(argument) != ty {
                return Err(self.error("unsupported or mismatched host argument type"));
            }

            parameters.push(value_type(ty).expect("integer host arguments"));
        }

        let results = match target.return_type {
            Type::Void => Vec::new(),
            Type::I32 | Type::I64 => vec![value_type(target.return_type).expect("integer result")],
            _ => return Err(self.error("unsupported host return type")),
        };

        let signature = self.signatures.index(&parameters, &results);
        let conditional = instruction.opcode == Opcode::CallIf;

        if conditional {
            let condition = instruction.args[0];
            self.push(sink, function, condition)?;
            sink.if_(BlockType::Empty);
            self.take_stores(sink, function, guest, condition)?;
        }

        sink.local_get(STATE);

        for &argument in arguments {
            self.push(sink, function, argument)?;
        }

        sink.i32_const(target.address as i32);
        sink.call_indirect(TABLE, signature);

        if !results.is_empty() {
            self.define(sink, index)?;
        }

        if conditional {
            sink.end();
        }

        Ok(())
    }

    fn flag_producer(&self, function: &Function, flags: Value) -> Result<FlagProducer, LowerError> {
        let Value::Flags(_) = flags else {
            return Err(self.error("test_flags expects flags"));
        };

        let producer = match function.instruction(flags).opcode {
            Opcode::Iadd => FlagProducer::Add,
            Opcode::Iadc => FlagProducer::AddCarry,
            Opcode::Isub => FlagProducer::Subtract,
            Opcode::Isbc => FlagProducer::SubtractCarry,
            Opcode::Band | Opcode::Bor | Opcode::Bxor => FlagProducer::Logical,
            _ => return Err(self.error("unsupported flag producer")),
        };

        Ok(producer)
    }

    fn flag(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        flags: Value,
        condition: FlagCondition,
    ) -> Result<(), LowerError> {
        let kind = self.flag_producer(function, flags)?;
        let producer = function.instruction(flags);
        let [a, b, carry] = producer.args;
        let result = Value::Result(InstructionId::from(flags));
        let wide = producer.ty == Type::I64;

        let negative = |sink: &mut Sink<'_>| -> Result<(), LowerError> {
            self.push(sink, function, result)?;
            zero(sink, wide);
            compare(sink, Condition::Slt, wide);

            Ok(())
        };

        let is_zero = |sink: &mut Sink<'_>| -> Result<(), LowerError> {
            self.push(sink, function, result)?;

            if wide {
                sink.i64_eqz();
            } else {
                sink.i32_eqz();
            }

            Ok(())
        };

        let carried = |sink: &mut Sink<'_>| -> Result<(), LowerError> {
            match kind {
                FlagProducer::Add | FlagProducer::AddCarry => {
                    self.push(sink, function, result)?;
                    self.push(sink, function, a)?;
                    compare(sink, Condition::Ult, wide);
                }
                FlagProducer::Subtract => {
                    self.push(sink, function, a)?;
                    self.push(sink, function, b)?;
                    compare(sink, Condition::Uge, wide);
                }
                FlagProducer::SubtractCarry => {
                    self.push(sink, function, a)?;
                    self.push(sink, function, b)?;
                    compare(sink, Condition::Ugt, wide);
                }
                FlagProducer::Logical => {
                    sink.i32_const(0);
                }
            }

            if matches!(kind, FlagProducer::AddCarry | FlagProducer::SubtractCarry) {
                let (left, right) = if kind == FlagProducer::AddCarry {
                    (result, a)
                } else {
                    (a, b)
                };

                self.push(sink, function, carry)?;
                self.push(sink, function, left)?;
                self.push(sink, function, right)?;
                compare(sink, Condition::Eq, wide);
                sink.i32_and();
                sink.i32_or();
            }

            Ok(())
        };

        let overflowed = |sink: &mut Sink<'_>| -> Result<(), LowerError> {
            let (first, second) = match kind {
                FlagProducer::Add | FlagProducer::AddCarry => ((a, result), (b, result)),
                FlagProducer::Subtract | FlagProducer::SubtractCarry => ((a, b), (a, result)),
                FlagProducer::Logical => {
                    sink.i32_const(0);
                    return Ok(());
                }
            };

            for (left, right) in [first, second] {
                self.push(sink, function, left)?;
                self.push(sink, function, right)?;
                integer(sink, Opcode::Bxor, wide);
            }

            integer(sink, Opcode::Band, wide);
            zero(sink, wide);
            compare(sink, Condition::Slt, wide);

            Ok(())
        };

        let less = |sink: &mut Sink<'_>| -> Result<(), LowerError> {
            match kind {
                FlagProducer::Subtract => {
                    self.push(sink, function, a)?;
                    self.push(sink, function, b)?;
                    compare(sink, Condition::Slt, wide);
                }
                FlagProducer::Logical => negative(sink)?,
                _ => {
                    negative(sink)?;
                    overflowed(sink)?;
                    sink.i32_xor();
                }
            }

            Ok(())
        };

        let less_equal = |sink: &mut Sink<'_>| -> Result<(), LowerError> {
            if kind == FlagProducer::Subtract {
                self.push(sink, function, a)?;
                self.push(sink, function, b)?;
                compare(sink, Condition::Sle, wide);
            } else {
                is_zero(sink)?;
                less(sink)?;
                sink.i32_or();
            }

            Ok(())
        };

        let inverted = matches!(
            condition,
            FlagCondition::NotZero
                | FlagCondition::NotCarry
                | FlagCondition::NotNegative
                | FlagCondition::NotOverflow
                | FlagCondition::GreaterEqual
                | FlagCondition::Greater
        );

        match condition {
            FlagCondition::Zero | FlagCondition::NotZero => is_zero(sink)?,
            FlagCondition::Carry | FlagCondition::NotCarry => carried(sink)?,
            FlagCondition::Negative | FlagCondition::NotNegative => negative(sink)?,
            FlagCondition::Overflow | FlagCondition::NotOverflow => overflowed(sink)?,
            FlagCondition::Less | FlagCondition::GreaterEqual => less(sink)?,
            FlagCondition::LessEqual | FlagCondition::Greater => less_equal(sink)?,
        }

        if inverted {
            sink.i32_eqz();
        }

        Ok(())
    }

    fn float_compare(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        condition: FloatCondition,
        [a, b]: [Value; 2],
    ) -> Result<(), LowerError> {
        let double = match function.value_type(a) {
            Type::F32 => false,
            Type::F64 => true,
            _ => return Err(self.error("floating point comparison type mismatch")),
        };

        if matches!(
            condition,
            FloatCondition::Ordered | FloatCondition::Unordered
        ) {
            let ordered = condition == FloatCondition::Ordered;

            for value in [a, b] {
                self.push(sink, function, value)?;
                self.push(sink, function, value)?;

                match (double, ordered) {
                    (false, true) => sink.f32_eq(),
                    (false, false) => sink.f32_ne(),
                    (true, true) => sink.f64_eq(),
                    (true, false) => sink.f64_ne(),
                };
            }

            if ordered {
                sink.i32_and();
            } else {
                sink.i32_or();
            }

            return Ok(());
        }

        self.push(sink, function, a)?;
        self.push(sink, function, b)?;

        match (condition, double) {
            (FloatCondition::Eq, false) => sink.f32_eq(),
            (FloatCondition::Eq, true) => sink.f64_eq(),
            (FloatCondition::Ne, false) => sink.f32_ne(),
            (FloatCondition::Ne, true) => sink.f64_ne(),
            (FloatCondition::Lt, false) => sink.f32_lt(),
            (FloatCondition::Lt, true) => sink.f64_lt(),
            (FloatCondition::Le, false) => sink.f32_le(),
            (FloatCondition::Le, true) => sink.f64_le(),
            (FloatCondition::Gt, false) => sink.f32_gt(),
            (FloatCondition::Gt, true) => sink.f64_gt(),
            (FloatCondition::Ge, false) => sink.f32_ge(),
            (FloatCondition::Ge, true) => sink.f64_ge(),
            (FloatCondition::Ordered | FloatCondition::Unordered, _) => unreachable!(),
        };

        Ok(())
    }

    fn float_unary(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let source = instruction.args[0];
        let from = function.value_type(source);
        let to = instruction.ty;

        self.push(sink, function, source)?;

        match (instruction.opcode, from, to) {
            (Opcode::Bitcast, Type::I32, Type::F32) => sink.f32_reinterpret_i32(),
            (Opcode::Bitcast, Type::F32, Type::I32) => sink.i32_reinterpret_f32(),
            (Opcode::Bitcast, Type::I64, Type::F64) => sink.f64_reinterpret_i64(),
            (Opcode::Bitcast, Type::F64, Type::I64) => sink.i64_reinterpret_f64(),
            (Opcode::Fconvert, Type::F32, Type::F64) => sink.f64_promote_f32(),
            (Opcode::Fconvert, Type::F64, Type::F32) => sink.f32_demote_f64(),
            (Opcode::FfromSint, Type::I32, Type::F32) => sink.f32_convert_i32_s(),
            (Opcode::FfromSint, Type::I32, Type::F64) => sink.f64_convert_i32_s(),
            (Opcode::FtoSintSat, Type::F32, Type::I32) => sink.i32_trunc_sat_f32_s(),
            (Opcode::FtoSintSat, Type::F64, Type::I32) => sink.i32_trunc_sat_f64_s(),
            (Opcode::Fsqrt, Type::F32, Type::F32) => sink.f32_sqrt(),
            (Opcode::Fsqrt, Type::F64, Type::F64) => sink.f64_sqrt(),
            _ => return Err(self.error("unsupported floating point unary operation")),
        };

        self.define(sink, index)
    }

    fn float_binary(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let [a, b, _] = instruction.args;
        let ty = instruction.ty;

        if function.value_type(a) != ty || function.value_type(b) != ty {
            return Err(self.error("floating point operand type mismatch"));
        }

        if matches!(instruction.opcode, Opcode::Fmin | Opcode::Fmax) {
            if ty == Type::F32X4 {
                self.push(sink, function, b)?;
                self.push(sink, function, a)?;

                if instruction.opcode == Opcode::Fmin {
                    sink.f32x4_pmin();
                } else {
                    sink.f32x4_pmax();
                }

                return self.define(sink, index);
            }

            let condition = if instruction.opcode == Opcode::Fmin {
                FloatCondition::Lt
            } else {
                FloatCondition::Gt
            };

            self.push(sink, function, a)?;
            self.push(sink, function, b)?;
            self.float_compare(sink, function, condition, [a, b])?;
            sink.select();

            return self.define(sink, index);
        }

        self.push(sink, function, a)?;
        self.push(sink, function, b)?;

        match (instruction.opcode, ty) {
            (Opcode::Fadd, Type::F32) => sink.f32_add(),
            (Opcode::Fadd, Type::F64) => sink.f64_add(),
            (Opcode::Fadd, Type::F32X4) => sink.f32x4_add(),
            (Opcode::Fsub, Type::F32) => sink.f32_sub(),
            (Opcode::Fsub, Type::F64) => sink.f64_sub(),
            (Opcode::Fsub, Type::F32X4) => sink.f32x4_sub(),
            (Opcode::Fmul, Type::F32) => sink.f32_mul(),
            (Opcode::Fmul, Type::F64) => sink.f64_mul(),
            (Opcode::Fmul, Type::F32X4) => sink.f32x4_mul(),
            (Opcode::Fdiv, Type::F32) => sink.f32_div(),
            (Opcode::Fdiv, Type::F64) => sink.f64_div(),
            (Opcode::Fdiv, Type::F32X4) => sink.f32x4_div(),
            _ => return Err(self.error("unsupported floating point operation")),
        };

        self.define(sink, index)
    }

    fn multiply_add(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let [a, b, c] = instruction.args;
        let double = match instruction.ty {
            Type::F32 => false,
            Type::F64 => true,
            _ => return Err(self.error("fma type mismatch")),
        };

        for value in [a, b] {
            self.push(sink, function, value)?;

            if double {
                sink.f64x2_splat();
            } else {
                sink.f32x4_splat();
            }
        }

        self.push(sink, function, c)?;

        if instruction.opcode == Opcode::Fms {
            self.push(sink, function, c)?;

            if double {
                sink.f64_neg();
            } else {
                sink.f32_neg();
            }

            self.float_compare(sink, function, FloatCondition::Unordered, [c, c])?;
            sink.select();
        }

        if double {
            sink.f64x2_splat();
            sink.f64x2_relaxed_madd();
            sink.f64x2_extract_lane(0);
        } else {
            sink.f32x4_splat();
            sink.f32x4_relaxed_madd();
            sink.f32x4_extract_lane(0);
        }

        self.define(sink, index)
    }

    fn shuffle(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let selector =
            u8::try_from(instruction.imm).map_err(|_| self.error("invalid shuffle selector"))?;

        for value in [instruction.args[0], instruction.args[1]] {
            self.push(sink, function, value)?;

            match function.value_type(value) {
                Type::F32 => {
                    sink.f32x4_splat();
                }
                Type::F32X4 => {}
                _ => return Err(self.error("shuffle operands must hold f32 lanes")),
            }
        }

        let mut lanes = [0; 16];

        for lane in 0..4 {
            let source = if lane < 2 { 0 } else { 16 };
            let selected = (selector >> (lane * 2)) & 3;

            for byte in 0..4 {
                lanes[lane as usize * 4 + byte] = source + selected * 4 + byte as u8;
            }
        }

        sink.i8x16_shuffle(lanes);
        self.define(sink, index)
    }

    fn convert(
        &self,
        sink: &mut Sink<'_>,
        function: &Function,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let source = instruction.args[0];
        let from = function.value_type(source);

        self.push(sink, function, source)?;

        match (instruction.opcode, from, instruction.ty) {
            (Opcode::Zext, Type::I32, Type::I64) => sink.i64_extend_i32_u(),
            (Opcode::Sext, Type::I32, Type::I64) => sink.i64_extend_i32_s(),
            (Opcode::Trunc, Type::I64, Type::I32) => sink.i32_wrap_i64(),
            (Opcode::SextInReg, Type::I32, Type::I32) if instruction.imm == 8 => {
                sink.i32_extend8_s()
            }
            (Opcode::SextInReg, Type::I32, Type::I32) if instruction.imm == 16 => {
                sink.i32_extend16_s()
            }
            (Opcode::SextInReg, Type::I64, Type::I64) if instruction.imm == 8 => {
                sink.i64_extend8_s()
            }
            (Opcode::SextInReg, Type::I64, Type::I64) if instruction.imm == 16 => {
                sink.i64_extend16_s()
            }
            (Opcode::SextInReg, Type::I64, Type::I64) if instruction.imm == 32 => {
                sink.i64_extend32_s()
            }
            _ => return Err(self.error(format!("unsupported {}", instruction.opcode))),
        };

        self.define(sink, index)
    }

    fn mark_live(&mut self, function: &Function, dead_code: bool) {
        let count = function.instructions.len();

        self.live.clear();
        self.live.resize(count, !dead_code);

        if !dead_code {
            return;
        }

        for index in (0..count).rev() {
            let instruction = &function.instructions[index];

            if !instruction.opcode.is_pure() {
                self.live[index] = true;
            }

            if !self.live[index] {
                continue;
            }

            if matches!(instruction.opcode, Opcode::LoadHost | Opcode::StoreHost) {
                let (base, _) = host_address(function, instruction.args[0]);
                self.live[base.index()] = true;

                if instruction.opcode == Opcode::StoreHost {
                    self.live[instruction.args[1].index()] = true;
                }

                continue;
            }

            for operand in instruction.operands(function) {
                self.live[operand.index()] = true;
            }
        }
    }

    fn assign_locals(&mut self, function: &Function) -> Result<(), LowerError> {
        self.locals.clear();
        self.locals.resize(function.instructions.len(), None);
        self.last_use.clear();
        self.last_use
            .resize(function.instructions.len(), Cell::new(0));
        self.uses.clear();
        self.uses.resize(function.instructions.len(), Cell::new(0));
        self.single_use.clear();
        self.single_use.resize(function.instructions.len(), false);
        self.declared.clear();

        for (index, instruction) in function.instructions.iter().enumerate() {
            if !self.live[index]
                || instruction.opcode == Opcode::Iconst
                || !instruction.has_result()
            {
                continue;
            }

            self.current = index;

            let ty = value_type(instruction.ty)
                .ok_or_else(|| self.error(format!("unsupported type {}", instruction.ty)))?;

            self.locals[index] = Some(FIRST_VALUE_LOCAL + self.declared.len() as u32);
            self.declared.push(ty);
        }

        Ok(())
    }

    fn reuse_locals(&mut self, function: &Function) -> Vec<(u32, ValType)> {
        let count = function.instructions.len();
        let mut expiring = vec![Vec::new(); count];

        for index in 0..count {
            if self.locals[index].is_some() {
                expiring[self.last_use[index].get().max(index)].push(index);
            }
        }

        let type_of = |index: usize| {
            value_type(function.instructions[index].ty).expect("values with locals have wasm types")
        };
        let mut free: Vec<(ValType, u32)> = Vec::new();
        self.declared.clear();

        for index in 0..count {
            if self.locals[index].is_none() {
                continue;
            }

            let ty = type_of(index);
            let reusable = function.instructions[index].opcode != Opcode::CallIf;
            let reused = free
                .iter()
                .position(|&(free_ty, _)| reusable && free_ty == ty)
                .map(|position| free.swap_remove(position).1);

            self.locals[index] = Some(reused.unwrap_or_else(|| {
                self.declared.push(ty);
                FIRST_VALUE_LOCAL + self.declared.len() as u32 - 1
            }));

            for &value in &expiring[index] {
                let local = self.locals[value].expect("expiring values have locals");
                free.push((type_of(value), local));
            }
        }

        let mut runs = SCRATCH_LOCALS.to_vec();

        for &ty in &self.declared {
            match runs.last_mut() {
                Some((count, last)) if *last == ty => *count += 1,
                _ => runs.push((1, ty)),
            }
        }

        runs
    }

    pub fn lower(
        &mut self,
        function: &Function,
        guest: &Guest,
        dead_code: bool,
        links: &HashMap<u64, u32>,
    ) -> Result<WasmFunction, LowerError> {
        self.current = function.instructions.len().saturating_sub(1);

        if !function.is_terminated() {
            return Err(self.error("function must end in exit or jump"));
        }

        self.mark_live(function, dead_code);
        self.assign_locals(function)?;
        self.emit(&mut WasmFunction::new([]), function, guest, links)?;

        for (single_use, uses) in self.single_use.iter_mut().zip(&self.uses) {
            *single_use = uses.get() == 1;
        }

        let runs = self.reuse_locals(function);
        let mut body = WasmFunction::new(runs);
        self.emit(&mut body, function, guest, links)?;

        Ok(body)
    }

    fn emit(
        &mut self,
        body: &mut WasmFunction,
        function: &Function,
        guest: &Guest,
        links: &HashMap<u64, u32>,
    ) -> Result<(), LowerError> {
        self.signatures.clear();
        self.pending.clear();
        self.pending_condition = None;
        self.successors.clear();

        let mut sink = Sink {
            instructions: body.instructions(),
            deferred: None,
        };

        for (index, instruction) in function.instructions.iter().enumerate() {
            self.current = index;

            if !self.live[index] {
                continue;
            }

            if !self.pending.is_empty()
                && !instruction.opcode.is_pure()
                && !matches!(
                    instruction.opcode,
                    Opcode::SetStateIf | Opcode::CallIf | Opcode::ExitIf | Opcode::JumpIf
                )
            {
                return Err(self.error("set_state_if must precede a conditional call or exit"));
            }

            self.instruction(&mut sink, function, guest, links, index)?;
        }

        sink.end();

        Ok(())
    }

    fn instruction(
        &mut self,
        sink: &mut Sink<'_>,
        function: &Function,
        guest: &Guest,
        links: &HashMap<u64, u32>,
        index: usize,
    ) -> Result<(), LowerError> {
        let instruction = &function.instructions[index];
        let [a, b, c] = instruction.args;

        match instruction.opcode {
            Opcode::Iconst => {}
            Opcode::GetState => {
                let slot = guest
                    .layout
                    .slots
                    .get(instruction.imm as usize)
                    .ok_or_else(|| self.error("slot index out of range"))?;

                if slot.ty != instruction.ty {
                    return Err(self.error("get_state type mismatch"));
                }

                self.load_state(sink, slot)?;
                self.define(sink, index)?;
            }
            Opcode::SetState => {
                let slot = guest
                    .layout
                    .slots
                    .get(instruction.imm as usize)
                    .ok_or_else(|| self.error("slot index out of range"))?;

                self.store_state(sink, function, slot, a)?;
            }
            Opcode::SetStateIf => {
                if guest.layout.slots.get(instruction.imm as usize).is_none() {
                    return Err(self.error("slot index out of range"));
                }

                if self
                    .pending_condition
                    .is_some_and(|condition| condition != b)
                {
                    return Err(self.error("set_state_if conditions differ"));
                }

                self.pending_condition = Some(b);
                self.pending.push((instruction.imm as usize, a));
            }
            Opcode::Iadd
            | Opcode::Isub
            | Opcode::Imul
            | Opcode::Udiv
            | Opcode::Sdiv
            | Opcode::Band
            | Opcode::Bor
            | Opcode::Bxor
            | Opcode::Shl
            | Opcode::Lshr
            | Opcode::Ashr
            | Opcode::Rotr => {
                let ty = instruction.ty;

                if !ty.is_int_or_bool()
                    || function.value_type(a) != ty
                    || function.value_type(b) != ty
                {
                    return Err(self.error("binary operand type mismatch"));
                }

                if ty == Type::Bool && !instruction.opcode.is_bitwise() {
                    return Err(self.error("boolean arithmetic is unsupported"));
                }

                value_type(ty).ok_or_else(|| self.error(format!("unsupported type {ty}")))?;

                self.push(sink, function, a)?;
                self.push(sink, function, b)?;
                integer(sink, instruction.opcode, ty == Type::I64);
                self.define(sink, index)?;
            }
            Opcode::Iadc | Opcode::Isbc => {
                let wide = match instruction.ty {
                    Type::I32 => false,
                    Type::I64 => true,
                    _ => return Err(self.error("carry operand type mismatch")),
                };

                if function.value_type(c) != Type::Bool {
                    return Err(self.error("carry operand type mismatch"));
                }

                self.push(sink, function, a)?;
                self.push(sink, function, b)?;

                let opcode = if instruction.opcode == Opcode::Iadc {
                    integer(sink, Opcode::Iadd, wide);
                    self.push(sink, function, c)?;
                    Opcode::Iadd
                } else {
                    integer(sink, Opcode::Isub, wide);
                    self.push(sink, function, c)?;
                    sink.i32_eqz();
                    Opcode::Isub
                };

                if wide {
                    sink.i64_extend_i32_u();
                }

                integer(sink, opcode, wide);
                self.define(sink, index)?;
            }
            Opcode::Bnot => {
                let wide = match instruction.ty {
                    Type::I32 => false,
                    Type::I64 => true,
                    _ => return Err(self.error("bnot lowering requires an integer operand")),
                };

                self.push(sink, function, a)?;

                if wide {
                    sink.i64_const(-1);
                } else {
                    sink.i32_const(-1);
                }

                integer(sink, Opcode::Bxor, wide);
                self.define(sink, index)?;
            }
            Opcode::Bswap => {
                let wide = match instruction.ty {
                    Type::I32 => false,
                    Type::I64 => true,
                    _ => return Err(self.error("unsupported byte swap width")),
                };

                if !instruction.ty.is_valid_access_size(instruction.imm) {
                    return Err(self.error("unsupported byte swap width"));
                }

                self.push(sink, function, a)?;
                swap_register(sink, instruction.imm, wide);
                self.define(sink, index)?;
            }
            Opcode::Zext | Opcode::Sext | Opcode::Trunc | Opcode::SextInReg => {
                self.convert(sink, function, index)?;
            }
            Opcode::Clz => {
                self.push(sink, function, a)?;

                match instruction.ty {
                    Type::I32 => sink.i32_clz(),
                    Type::I64 => sink.i64_clz(),
                    _ => return Err(self.error("clz lowering requires an integer operand")),
                };

                self.define(sink, index)?;
            }
            Opcode::Icmp => {
                let ty = function.value_type(a);
                let condition = Condition::try_from(instruction.imm)
                    .map_err(|_| self.error("invalid comparison condition"))?;
                let signed = matches!(
                    condition,
                    Condition::Slt | Condition::Sle | Condition::Sgt | Condition::Sge
                );

                if !matches!(ty, Type::Bool | Type::I32 | Type::I64)
                    || function.value_type(b) != ty
                    || (ty == Type::Bool && signed)
                {
                    return Err(self.error("comparison type mismatch"));
                }

                self.push(sink, function, a)?;
                self.push(sink, function, b)?;
                compare(sink, condition, ty == Type::I64);
                self.define(sink, index)?;
            }
            Opcode::TestFlags => {
                let condition = FlagCondition::try_from(instruction.imm)
                    .map_err(|_| self.error("invalid flag condition"))?;

                self.flag(sink, function, a, condition)?;
                self.define(sink, index)?;
            }
            Opcode::Select => {
                if function.value_type(a) != instruction.ty
                    || function.value_type(b) != instruction.ty
                    || function.value_type(instruction.select_cond()) != Type::Bool
                {
                    return Err(self.error("select type mismatch"));
                }

                self.push(sink, function, a)?;
                self.push(sink, function, b)?;
                self.push(sink, function, instruction.select_cond())?;
                sink.select();
                self.define(sink, index)?;
            }
            Opcode::Fcmp => {
                let condition = FloatCondition::try_from(instruction.imm)
                    .map_err(|_| self.error("invalid floating point condition"))?;

                if function.value_type(b) != function.value_type(a) {
                    return Err(self.error("floating point comparison type mismatch"));
                }

                self.float_compare(sink, function, condition, [a, b])?;
                self.define(sink, index)?;
            }
            Opcode::Bitcast
            | Opcode::Fconvert
            | Opcode::Fsqrt
            | Opcode::FfromSint
            | Opcode::FtoSintSat => self.float_unary(sink, function, index)?,
            Opcode::Fadd
            | Opcode::Fsub
            | Opcode::Fmul
            | Opcode::Fdiv
            | Opcode::Fmin
            | Opcode::Fmax => self.float_binary(sink, function, index)?,
            Opcode::Fma | Opcode::Fms => self.multiply_add(sink, function, index)?,
            Opcode::Shuffle => self.shuffle(sink, function, index)?,
            Opcode::ExtractLane => {
                if function.value_type(a) != Type::F32X4 || instruction.imm >= 4 {
                    return Err(self.error("invalid lane extraction"));
                }

                self.push(sink, function, a)?;
                sink.f32x4_extract_lane(instruction.imm as u8);
                self.define(sink, index)?;
            }
            Opcode::Load => self.load(sink, function, guest, index, a, instruction.imm)?,
            Opcode::Store => self.store(sink, function, guest, [a, b], instruction.imm)?,
            Opcode::LoadHost => self.load_host(sink, function, index)?,
            Opcode::StoreHost => self.store_host(sink, function, index)?,
            Opcode::Call | Opcode::CallIf => self.call(sink, function, guest, index)?,
            Opcode::StateAddress => {
                sink.local_get(STATE);
                sink.i64_extend_i32_u();
                self.define(sink, index)?;
            }
            Opcode::ExitIf => {
                self.push(sink, function, a)?;
                sink.if_(BlockType::Empty);
                self.take_stores(sink, function, guest, a)?;
                self.exit(sink);
                sink.end();
            }
            Opcode::Exit => self.exit(sink),
            Opcode::Jump | Opcode::JumpIf => {
                let target = function
                    .jump_target(instruction)
                    .ok_or_else(|| self.error("jump target index out of range"))?;

                if instruction.opcode == Opcode::Jump {
                    return self.jump(sink, links, target);
                }

                self.push(sink, function, a)?;
                sink.if_(BlockType::Empty);
                self.take_stores(sink, function, guest, a)?;
                self.jump(sink, links, target)?;
                sink.end();
            }
            Opcode::JumpIndirect | Opcode::JumpReturn => {
                self.jump_indirect(sink, function, a)?;
            }
            Opcode::PushReturn => {
                function
                    .jump_target(instruction)
                    .ok_or_else(|| self.error("return address index out of range"))?;
            }
        }

        Ok(())
    }
}
