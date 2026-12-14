use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::ops::Range;

use crate::{HostFunctionId, HostFunctions, InstructionId, Slot, Type, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Opcode {
    Iconst,
    Bitcast,
    Fconvert,
    Fsqrt,
    FfromSint,
    FtoSintSat,
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fmin,
    Fmax,
    Fcmp,
    Fma,
    Fms,
    GetState,
    SetState,
    SetStateIf,
    Iadd,
    Isub,
    Imul,
    Udiv,
    Sdiv,
    Band,
    Bor,
    Bxor,
    Shl,
    Lshr,
    Ashr,
    Rotr,
    Bnot,
    Bswap,
    Zext,
    Sext,
    SextInReg,
    Trunc,
    Clz,
    Icmp,
    Select,
    Load,
    LoadHost,
    Store,
    StoreHost,
    Call,
    CallIf,
    ExitIf,
    Exit,
    JumpIf,
    Jump,
    JumpIndirect,
    JumpReturn,
    PushReturn,
    Iadc,
    Isbc,
    TestFlags,
    StateAddress,
    Shuffle,
    ExtractLane,
}

impl Opcode {
    pub const fn name(self) -> &'static str {
        match self {
            Opcode::Iconst => "iconst",
            Opcode::Bitcast => "bitcast",
            Opcode::Fconvert => "fconvert",
            Opcode::Fsqrt => "fsqrt",
            Opcode::FfromSint => "ffrom_sint",
            Opcode::FtoSintSat => "fto_sint_sat",
            Opcode::Fadd => "fadd",
            Opcode::Fsub => "fsub",
            Opcode::Fmul => "fmul",
            Opcode::Fdiv => "fdiv",
            Opcode::Fmin => "fmin",
            Opcode::Fmax => "fmax",
            Opcode::Fcmp => "fcmp",
            Opcode::Fma => "fma",
            Opcode::Fms => "fms",
            Opcode::GetState => "get_state",
            Opcode::SetState => "set_state",
            Opcode::SetStateIf => "set_state_if",
            Opcode::Iadd => "iadd",
            Opcode::Isub => "isub",
            Opcode::Imul => "imul",
            Opcode::Udiv => "udiv",
            Opcode::Sdiv => "sdiv",
            Opcode::Band => "band",
            Opcode::Bor => "bor",
            Opcode::Bxor => "bxor",
            Opcode::Shl => "shl",
            Opcode::Lshr => "lshr",
            Opcode::Ashr => "ashr",
            Opcode::Rotr => "rotr",
            Opcode::Bnot => "bnot",
            Opcode::Bswap => "bswap",
            Opcode::Zext => "zext",
            Opcode::Sext => "sext",
            Opcode::SextInReg => "sext_inreg",
            Opcode::Trunc => "trunc",
            Opcode::Clz => "clz",
            Opcode::Icmp => "icmp",
            Opcode::Select => "select",
            Opcode::Load => "load",
            Opcode::LoadHost => "load_host",
            Opcode::Store => "store",
            Opcode::StoreHost => "store_host",
            Opcode::Call => "call",
            Opcode::CallIf => "call_if",
            Opcode::ExitIf => "exit_if",
            Opcode::Exit => "exit",
            Opcode::JumpIf => "jump_if",
            Opcode::Jump => "jump",
            Opcode::JumpIndirect => "jump_indirect",
            Opcode::JumpReturn => "jump_return",
            Opcode::PushReturn => "push_return",
            Opcode::Iadc => "iadc",
            Opcode::Isbc => "isbc",
            Opcode::TestFlags => "test_flags",
            Opcode::StateAddress => "state_address",
            Opcode::Shuffle => "shuffle",
            Opcode::ExtractLane => "extract_lane",
        }
    }

    pub const fn is_pure(self) -> bool {
        self.is_binary()
            || self.is_float_binary()
            || self.is_float_unary()
            || self.is_multiply_add()
            || matches!(
                self,
                Opcode::Fcmp
                    | Opcode::Iconst
                    | Opcode::GetState
                    | Opcode::Bnot
                    | Opcode::Bswap
                    | Opcode::Zext
                    | Opcode::Sext
                    | Opcode::SextInReg
                    | Opcode::Trunc
                    | Opcode::Clz
                    | Opcode::Icmp
                    | Opcode::Select
                    | Opcode::Iadc
                    | Opcode::Isbc
                    | Opcode::TestFlags
                    | Opcode::StateAddress
                    | Opcode::Shuffle
                    | Opcode::ExtractLane
            )
    }

    pub const fn is_float_binary(self) -> bool {
        matches!(
            self,
            Opcode::Fadd | Opcode::Fsub | Opcode::Fmul | Opcode::Fdiv | Opcode::Fmin | Opcode::Fmax
        )
    }

    pub const fn is_float_unary(self) -> bool {
        matches!(
            self,
            Opcode::Bitcast
                | Opcode::Fconvert
                | Opcode::Fsqrt
                | Opcode::FfromSint
                | Opcode::FtoSintSat
        )
    }

    pub const fn is_multiply_add(self) -> bool {
        matches!(self, Opcode::Fma | Opcode::Fms)
    }

    pub const fn is_call(self) -> bool {
        matches!(self, Opcode::Call | Opcode::CallIf)
    }

    pub const fn converts(self, from: Type, to: Type) -> bool {
        match self {
            Opcode::Bitcast => matches!(
                (from, to),
                (Type::I32, Type::F32)
                    | (Type::F32, Type::I32)
                    | (Type::I64, Type::F64)
                    | (Type::F64, Type::I64)
            ),
            Opcode::Fconvert => {
                matches!((from, to), (Type::F32, Type::F64) | (Type::F64, Type::F32))
            }
            Opcode::FfromSint => matches!((from, to), (Type::I32, Type::F32 | Type::F64)),
            Opcode::FtoSintSat => matches!((from, to), (Type::F32 | Type::F64, Type::I32)),
            Opcode::Fsqrt => matches!((from, to), (Type::F32, Type::F32) | (Type::F64, Type::F64)),
            _ => false,
        }
    }

    pub const fn supports_flags(self) -> bool {
        matches!(
            self,
            Self::Iadd | Self::Isub | Self::Iadc | Self::Isbc | Self::Band | Self::Bor | Self::Bxor
        )
    }

    pub const fn is_binary(self) -> bool {
        self.is_bitwise()
            || self.is_shift()
            || matches!(
                self,
                Opcode::Iadd | Opcode::Isub | Opcode::Imul | Opcode::Udiv | Opcode::Sdiv
            )
    }

    pub const fn is_bitwise(self) -> bool {
        matches!(self, Opcode::Band | Opcode::Bor | Opcode::Bxor)
    }

    pub const fn is_shift(self) -> bool {
        matches!(
            self,
            Opcode::Shl | Opcode::Lshr | Opcode::Ashr | Opcode::Rotr
        )
    }

    pub const fn is_terminator(self) -> bool {
        matches!(
            self,
            Opcode::Exit | Opcode::Jump | Opcode::JumpIndirect | Opcode::JumpReturn
        )
    }

    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            Opcode::Iadd | Opcode::Imul | Opcode::Band | Opcode::Bor | Opcode::Bxor
        )
    }

    pub const fn num_args(self) -> usize {
        match self {
            Opcode::Iconst
            | Opcode::GetState
            | Opcode::Call
            | Opcode::Exit
            | Opcode::Jump
            | Opcode::PushReturn
            | Opcode::StateAddress => 0,
            Opcode::Bitcast
            | Opcode::Fconvert
            | Opcode::Fsqrt
            | Opcode::FfromSint
            | Opcode::FtoSintSat
            | Opcode::SetState
            | Opcode::Bnot
            | Opcode::Bswap
            | Opcode::Zext
            | Opcode::Sext
            | Opcode::SextInReg
            | Opcode::Trunc
            | Opcode::Clz
            | Opcode::Load
            | Opcode::LoadHost
            | Opcode::CallIf
            | Opcode::ExitIf
            | Opcode::JumpIf
            | Opcode::JumpIndirect
            | Opcode::JumpReturn
            | Opcode::TestFlags
            | Opcode::ExtractLane => 1,
            Opcode::Fcmp
            | Opcode::Fadd
            | Opcode::Fsub
            | Opcode::Fmul
            | Opcode::Fdiv
            | Opcode::Fmin
            | Opcode::Fmax
            | Opcode::Iadd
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
            | Opcode::Rotr
            | Opcode::Icmp
            | Opcode::Select
            | Opcode::Store
            | Opcode::StoreHost
            | Opcode::SetStateIf
            | Opcode::Shuffle => 2,
            Opcode::Iadc | Opcode::Isbc | Opcode::Fma | Opcode::Fms => 3,
        }
    }

    pub fn eval(self, x: u64, y: u64, bits: u32) -> Option<u64> {
        let n = (y % u64::from(bits)) as u32;

        Some(match self {
            Opcode::Iadd => x.wrapping_add(y),
            Opcode::Isub => x.wrapping_sub(y),
            Opcode::Imul => x.wrapping_mul(y),
            Opcode::Udiv => x.checked_div(y)?,
            Opcode::Sdiv => {
                let quotient = sign_extend(x, bits).checked_div(sign_extend(y, bits))?;

                if sign_extend(quotient as u64, bits) != quotient {
                    return None;
                }

                quotient as u64
            }
            Opcode::Band => x & y,
            Opcode::Bor => x | y,
            Opcode::Bxor => x ^ y,
            Opcode::Shl => x << n,
            Opcode::Lshr => x >> n,
            Opcode::Ashr => (sign_extend(x, bits) >> n) as u64,
            Opcode::Rotr if n == 0 => x,
            Opcode::Rotr => (x >> n) | (x << (bits - n)),
            _ => return None,
        })
    }
}

impl fmt::Display for Opcode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FloatCondition {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Ordered,
    Unordered,
}

impl FloatCondition {
    const ALL: [FloatCondition; 8] = [
        FloatCondition::Eq,
        FloatCondition::Ne,
        FloatCondition::Lt,
        FloatCondition::Le,
        FloatCondition::Gt,
        FloatCondition::Ge,
        FloatCondition::Ordered,
        FloatCondition::Unordered,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            FloatCondition::Eq => "eq",
            FloatCondition::Ne => "ne",
            FloatCondition::Lt => "lt",
            FloatCondition::Le => "le",
            FloatCondition::Gt => "gt",
            FloatCondition::Ge => "ge",
            FloatCondition::Ordered => "ordered",
            FloatCondition::Unordered => "unordered",
        }
    }
}

impl TryFrom<u32> for FloatCondition {
    type Error = u32;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::ALL.get(value as usize).copied().ok_or(value)
    }
}

impl fmt::Display for FloatCondition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

pub(crate) fn sign_extend(x: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((x << shift) as i64) >> shift
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Condition {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

impl Condition {
    const ALL: [Condition; 10] = [
        Condition::Eq,
        Condition::Ne,
        Condition::Ult,
        Condition::Ule,
        Condition::Ugt,
        Condition::Uge,
        Condition::Slt,
        Condition::Sle,
        Condition::Sgt,
        Condition::Sge,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Condition::Eq => "eq",
            Condition::Ne => "ne",
            Condition::Ult => "ult",
            Condition::Ule => "ule",
            Condition::Ugt => "ugt",
            Condition::Uge => "uge",
            Condition::Slt => "slt",
            Condition::Sle => "sle",
            Condition::Sgt => "sgt",
            Condition::Sge => "sge",
        }
    }

    pub const fn swapped(self) -> Condition {
        match self {
            Condition::Eq => Condition::Eq,
            Condition::Ne => Condition::Ne,
            Condition::Ult => Condition::Ugt,
            Condition::Ule => Condition::Uge,
            Condition::Ugt => Condition::Ult,
            Condition::Uge => Condition::Ule,
            Condition::Slt => Condition::Sgt,
            Condition::Sle => Condition::Sge,
            Condition::Sgt => Condition::Slt,
            Condition::Sge => Condition::Sle,
        }
    }

    pub const fn inverted(self) -> Condition {
        match self {
            Condition::Eq => Condition::Ne,
            Condition::Ne => Condition::Eq,
            Condition::Ult => Condition::Uge,
            Condition::Ule => Condition::Ugt,
            Condition::Ugt => Condition::Ule,
            Condition::Uge => Condition::Ult,
            Condition::Slt => Condition::Sge,
            Condition::Sle => Condition::Sgt,
            Condition::Sgt => Condition::Sle,
            Condition::Sge => Condition::Slt,
        }
    }

    pub fn eval(self, a: u64, b: u64, bits: u32) -> bool {
        assert!((1..=64).contains(&bits), "invalid comparison width: {bits}");

        let mask = u64::MAX >> (64 - bits);
        let (a, b) = (a & mask, b & mask);
        let (sa, sb) = (sign_extend(a, bits), sign_extend(b, bits));

        match self {
            Condition::Eq => a == b,
            Condition::Ne => a != b,
            Condition::Ult => a < b,
            Condition::Ule => a <= b,
            Condition::Ugt => a > b,
            Condition::Uge => a >= b,
            Condition::Slt => sa < sb,
            Condition::Sle => sa <= sb,
            Condition::Sgt => sa > sb,
            Condition::Sge => sa >= sb,
        }
    }
}

impl TryFrom<u32> for Condition {
    type Error = u32;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::ALL.get(value as usize).copied().ok_or(value)
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FlagCondition {
    Zero,
    NotZero,
    Carry,
    NotCarry,
    Negative,
    NotNegative,
    Overflow,
    NotOverflow,
    Less,
    GreaterEqual,
    LessEqual,
    Greater,
}

impl FlagCondition {
    pub const fn inverted(self) -> Self {
        match self {
            Self::Zero => Self::NotZero,
            Self::NotZero => Self::Zero,
            Self::Carry => Self::NotCarry,
            Self::NotCarry => Self::Carry,
            Self::Negative => Self::NotNegative,
            Self::NotNegative => Self::Negative,
            Self::Overflow => Self::NotOverflow,
            Self::NotOverflow => Self::Overflow,
            Self::Less => Self::GreaterEqual,
            Self::GreaterEqual => Self::Less,
            Self::LessEqual => Self::Greater,
            Self::Greater => Self::LessEqual,
        }
    }

    pub const fn eval(self, negative: bool, zero: bool, carry: bool, overflow: bool) -> bool {
        match self {
            Self::Zero => zero,
            Self::NotZero => !zero,
            Self::Carry => carry,
            Self::NotCarry => !carry,
            Self::Negative => negative,
            Self::NotNegative => !negative,
            Self::Overflow => overflow,
            Self::NotOverflow => !overflow,
            Self::Less => negative != overflow,
            Self::GreaterEqual => negative == overflow,
            Self::LessEqual => zero || negative != overflow,
            Self::Greater => !zero && negative == overflow,
        }
    }

    const ALL: [Self; 12] = [
        Self::Zero,
        Self::NotZero,
        Self::Carry,
        Self::NotCarry,
        Self::Negative,
        Self::NotNegative,
        Self::Overflow,
        Self::NotOverflow,
        Self::Less,
        Self::GreaterEqual,
        Self::LessEqual,
        Self::Greater,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::NotZero => "not_zero",
            Self::Carry => "carry",
            Self::NotCarry => "not_carry",
            Self::Negative => "negative",
            Self::NotNegative => "not_negative",
            Self::Overflow => "overflow",
            Self::NotOverflow => "not_overflow",
            Self::Less => "less",
            Self::GreaterEqual => "greater_equal",
            Self::LessEqual => "less_equal",
            Self::Greater => "greater",
        }
    }
}

impl TryFrom<u32> for FlagCondition {
    type Error = u32;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::ALL.get(value as usize).copied().ok_or(value)
    }
}

impl fmt::Display for FlagCondition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Instruction {
    pub opcode: Opcode,
    pub ty: Type,
    pub args: [Value; 3],
    pub imm: u32,
}

const _: () = assert!(size_of::<Instruction>() == 32);

impl Instruction {
    pub fn slot(&self) -> Slot {
        Slot(u16::try_from(self.imm).expect("bad slot index"))
    }

    pub fn cc(&self) -> Condition {
        Condition::try_from(self.imm).expect("bad condition code")
    }

    pub fn flag_cc(&self) -> FlagCondition {
        FlagCondition::try_from(self.imm).expect("bad flag condition")
    }

    pub fn select_cond(&self) -> Value {
        Value::Result(InstructionId(self.imm))
    }

    pub fn has_result(&self) -> bool {
        self.ty != Type::Void
    }

    pub fn operands<'a>(&'a self, function: &'a Function) -> impl Iterator<Item = Value> + 'a {
        let condition = (self.opcode == Opcode::Select).then(|| self.select_cond());

        let call_arguments = if self.opcode.is_call() {
            let call = &function.calls[self.imm as usize];
            function
                .call_args(call)
                .expect("call arguments out of range")
        } else {
            &[]
        };

        let args = self.args[..self.opcode.num_args()].iter().copied();
        let call_arguments = call_arguments.iter().copied();

        args.chain(condition).chain(call_arguments)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub function: HostFunctionId,
    pub arguments: Range<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Simplified {
    Value(Value),
    Const(u64),
    Operands(Value, Value),
}

#[derive(Clone, Debug, Default)]
pub struct Function {
    pub name: String,
    pub instructions: Vec<Instruction>,
    pub consts: Vec<u64>,
    pub calls: Vec<Call>,
    pub call_arguments: Vec<Value>,
    pub comment: Option<String>,
    pub instruction_comments: BTreeMap<InstructionId, String>,
}

impl Function {
    pub fn clear(&mut self) {
        let Function {
            name,
            instructions,
            consts,
            calls,
            call_arguments,
            comment,
            instruction_comments,
        } = self;

        name.clear();
        instructions.clear();
        consts.clear();
        calls.clear();
        call_arguments.clear();
        *comment = None;
        instruction_comments.clear();
    }

    pub fn is_terminated(&self) -> bool {
        self.instructions
            .last()
            .is_some_and(|instruction| instruction.opcode.is_terminator())
    }

    pub fn instruction(&self, value: Value) -> &Instruction {
        &self.instructions[value.index()]
    }

    pub fn push(&mut self, opcode: Opcode, ty: Type, args: [Value; 3], imm: u32) -> Value {
        let index = u32::try_from(self.instructions.len()).expect("too many instructions");

        assert_ne!(
            index,
            u32::MAX,
            "instruction index reserved for Value::NONE"
        );

        self.instructions.push(Instruction {
            opcode,
            ty,
            args,
            imm,
        });

        Value::Result(InstructionId(index))
    }

    pub fn push_const(&mut self, ty: Type, value: u64) -> Value {
        let value = value & ty.mask();

        let imm = match ty {
            Type::I64 => {
                let index = u32::try_from(self.consts.len()).expect("too many constants");
                self.consts.push(value);
                index
            }
            _ => value as u32,
        };

        self.push(Opcode::Iconst, ty, [Value::NONE; 3], imm)
    }

    pub fn push_target(&mut self, target: u64) -> u32 {
        let index = u32::try_from(self.consts.len()).expect("too many constants");
        self.consts.push(target);

        index
    }

    pub fn jump_target(&self, instruction: &Instruction) -> Option<u64> {
        if !matches!(
            instruction.opcode,
            Opcode::Jump | Opcode::JumpIf | Opcode::PushReturn
        ) {
            return None;
        }

        self.consts.get(instruction.imm as usize).copied()
    }

    pub fn simplify_binary(&self, opcode: Opcode, a: Value, b: Value) -> Simplified {
        let ty = self.value_type(a);
        let bits = ty.bits();
        let (ca, cb) = (self.const_value(a), self.const_value(b));

        if let (Some(x), Some(y)) = (ca, cb)
            && let Some(result) = opcode.eval(x, y, bits)
        {
            return Simplified::Const(result);
        }

        let (a, b, cb) = if ca.is_some() && opcode.is_commutative() {
            (b, a, ca)
        } else {
            (a, b, cb)
        };

        match (opcode, cb) {
            (Opcode::Iadd | Opcode::Isub | Opcode::Bor | Opcode::Bxor, Some(0)) => {
                return Simplified::Value(a);
            }
            (opcode, Some(n)) if opcode.is_shift() && n % u64::from(bits) == 0 => {
                return Simplified::Value(a);
            }
            (Opcode::Imul, Some(0)) => return Simplified::Const(0),
            (Opcode::Imul | Opcode::Udiv | Opcode::Sdiv, Some(1)) => return Simplified::Value(a),
            (Opcode::Band, Some(0)) => return Simplified::Value(b),
            (Opcode::Band, Some(mask)) if mask == ty.mask() => return Simplified::Value(a),
            (Opcode::Bor, Some(mask)) if mask == ty.mask() => return Simplified::Value(b),
            _ => {}
        }

        if a == b {
            match opcode {
                Opcode::Band | Opcode::Bor => return Simplified::Value(a),
                Opcode::Isub | Opcode::Bxor => return Simplified::Const(0),
                _ => {}
            }
        }

        Simplified::Operands(a, b)
    }

    pub fn value_type(&self, value: Value) -> Type {
        match value {
            Value::Result(_) => self.instruction(value).ty,
            Value::Flags(_) => Type::Flags,
        }
    }

    pub fn const_value(&self, value: Value) -> Option<u64> {
        let Value::Result(_) = value else {
            return None;
        };

        let instruction = self.instruction(value);

        if instruction.opcode != Opcode::Iconst {
            return None;
        }

        Some(match instruction.ty {
            Type::I64 => self.consts[instruction.imm as usize],
            _ => instruction.imm.into(),
        })
    }

    pub fn call_args(&self, call: &Call) -> Option<&[Value]> {
        self.call_arguments
            .get(call.arguments.start as usize..call.arguments.end as usize)
    }

    pub fn display<'a>(&'a self, host: &'a HostFunctions) -> FunctionDisplay<'a> {
        FunctionDisplay {
            function: self,
            host,
        }
    }

    fn write_instruction(
        &self,
        host: &HostFunctions,
        out: &mut impl fmt::Write,
        index: usize,
        instruction: &Instruction,
    ) -> fmt::Result {
        let Instruction {
            opcode,
            ty,
            args: [a, b, c],
            imm,
        } = *instruction;

        if instruction.has_result() {
            write!(out, "v{index}: {ty} = ")?;
        }

        write!(out, "{opcode}")?;

        match opcode {
            Opcode::Iconst if ty == Type::I64 => match self.consts.get(imm as usize) {
                Some(value) => write!(out, " {value}"),
                None => write!(out, " <invalid constant {imm}>"),
            },
            Opcode::Iconst => write!(out, " {imm}"),
            Opcode::GetState => write!(out, " slot{imm}"),
            Opcode::SetState => write!(out, " slot{imm}, {a}"),
            Opcode::SetStateIf => write!(out, " {b}, slot{imm}, {a}"),
            Opcode::Fadd
            | Opcode::Fsub
            | Opcode::Fmul
            | Opcode::Fdiv
            | Opcode::Fmin
            | Opcode::Fmax
            | Opcode::Iadd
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
            | Opcode::Rotr => write!(out, " {a}, {b}"),
            Opcode::Iadc | Opcode::Isbc | Opcode::Fma | Opcode::Fms => {
                write!(out, " {a}, {b}, {c}")
            }
            Opcode::Bitcast
            | Opcode::Fconvert
            | Opcode::Fsqrt
            | Opcode::FfromSint
            | Opcode::FtoSintSat
            | Opcode::Bnot
            | Opcode::Zext
            | Opcode::Sext
            | Opcode::Trunc
            | Opcode::Clz
            | Opcode::ExitIf
            | Opcode::JumpIndirect
            | Opcode::JumpReturn => {
                write!(out, " {a}")
            }
            Opcode::Icmp => match Condition::try_from(imm) {
                Ok(condition) => write!(out, " {condition}, {a}, {b}"),
                Err(value) => write!(out, " <invalid condition {value}>, {a}, {b}"),
            },
            Opcode::Fcmp => match FloatCondition::try_from(imm) {
                Ok(condition) => write!(out, " {condition}, {a}, {b}"),
                Err(value) => write!(out, " <invalid condition {value}>, {a}, {b}"),
            },
            Opcode::SextInReg => write!(out, " .{imm} {a}"),
            Opcode::Bswap => write!(out, " .{imm} {a}"),
            Opcode::Shuffle => write!(out, " .{imm:#04x} {a}, {b}"),
            Opcode::ExtractLane => write!(out, " .{imm} {a}"),
            Opcode::TestFlags => match FlagCondition::try_from(imm) {
                Ok(condition) => write!(out, " {condition}, {a}"),
                Err(value) => write!(out, " <invalid flag condition {value}>, {a}"),
            },
            Opcode::Select => write!(out, " {}, {a}, {b}", instruction.select_cond()),
            Opcode::Load | Opcode::LoadHost => write!(out, ".{imm} [{a}]"),
            Opcode::Store | Opcode::StoreHost => write!(out, ".{imm} [{a}], {b}"),
            Opcode::Call | Opcode::CallIf => {
                if instruction.opcode == Opcode::CallIf {
                    write!(out, " {a},")?;
                }
                let Some(call) = self.calls.get(imm as usize) else {
                    return write!(out, " <invalid call {imm}>");
                };

                match host.get(call.function) {
                    Some(host_function) => write!(out, " @{}(", host_function.name)?,
                    None => write!(out, " <invalid host function {}>(", call.function.0)?,
                }

                match self.call_args(call) {
                    Some(arguments) => write_joined(out, arguments, ", ")?,
                    None => out.write_str("<invalid arguments>")?,
                }

                out.write_char(')')
            }
            Opcode::Exit | Opcode::StateAddress => Ok(()),
            Opcode::Jump | Opcode::JumpIf | Opcode::PushReturn => {
                if opcode == Opcode::JumpIf {
                    write!(out, " {a},")?;
                }

                match self.consts.get(imm as usize) {
                    Some(target) => write!(out, " 0x{target:x}"),
                    None => write!(out, " <invalid target {imm}>"),
                }
            }
        }
    }
}

pub struct FunctionDisplay<'a> {
    function: &'a Function,
    host: &'a HostFunctions,
}

impl fmt::Display for FunctionDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let FunctionDisplay { function, host } = *self;

        if let Some(comment) = &function.comment {
            for line in comment.lines() {
                writeln!(f, "; {line}")?;
            }
        }

        let name = if function.name.is_empty() {
            "anonymous"
        } else {
            &function.name
        };

        writeln!(f, "func {name} {{")?;

        let mut body = String::new();
        let mut lines = Vec::with_capacity(function.instructions.len());
        let mut comment_tab = 1;

        for (index, instruction) in function.instructions.iter().enumerate() {
            let start = body.len();

            body.push_str("  ");
            function.write_instruction(host, &mut body, index, instruction)?;

            let line = start..body.len();

            comment_tab = comment_tab.max(line.len() / 8 + 1);
            lines.push(line);
        }

        for (index, line) in (0..).zip(lines) {
            let line = &body[line];
            f.write_str(line)?;

            if let Some(comment) = function.instruction_comments.get(&InstructionId(index)) {
                for _ in line.len() / 8..comment_tab {
                    f.write_char('\t')?;
                }

                f.write_str("; ")?;
                write_joined(f, comment.lines(), " | ")?;
            }

            writeln!(f)?;
        }

        writeln!(f, "}}")
    }
}

pub(crate) fn write_joined<T: fmt::Display>(
    out: &mut impl fmt::Write,
    items: impl IntoIterator<Item = T>,
    separator: &str,
) -> fmt::Result {
    for (index, item) in items.into_iter().enumerate() {
        if index != 0 {
            out.write_str(separator)?;
        }

        write!(out, "{item}")?;
    }

    Ok(())
}
