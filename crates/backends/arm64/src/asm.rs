use dynasmrt::aarch64::Aarch64Relocation;
use dynasmrt::{DynamicLabel, DynasmApi, VecAssembler};

pub use dynasmrt::aarch64::{encode_logical_immediate_32bit, encode_logical_immediate_64bit};

pub type Ops = VecAssembler<Aarch64Relocation>;

pub const ZR: u8 = 31;
pub const SP: u8 = 31;
pub const NZCV: u32 = 0x5a10;

macro_rules! asm {
    ($ops:expr; $($t:tt)*) => {{
        #[allow(unused_imports)]
        use dynasmrt::{DynasmApi as _, DynasmLabelApi as _};

        #[allow(clippy::useless_conversion)]
        let result = dynasmrt::dynasm!($ops ; .arch aarch64 ; $($t)*);

        result
    }};
}

macro_rules! sized {
    ($ops:expr, $wide:expr; $($t:tt)*) => {
        if $wide {
            $crate::asm::sized!(@x $ops; []; $($t)*)
        } else {
            $crate::asm::sized!(@w $ops; []; $($t)*)
        }
    };
    (@x $ops:expr; [$($d:tt)*]; RSP $r:tt $($rest:tt)*) => { $crate::asm::sized!(@x $ops; [$($d)* XSP $r]; $($rest)*) };
    (@x $ops:expr; [$($d:tt)*]; R $r:tt $($rest:tt)*) => { $crate::asm::sized!(@x $ops; [$($d)* X $r]; $($rest)*) };
    (@x $ops:expr; [$($d:tt)*]; $t:tt $($rest:tt)*) => { $crate::asm::sized!(@x $ops; [$($d)* $t]; $($rest)*) };
    (@x $ops:expr; [$($d:tt)*];) => { $crate::asm::asm!($ops; $($d)*) };
    (@w $ops:expr; [$($d:tt)*]; RSP $r:tt $($rest:tt)*) => { $crate::asm::sized!(@w $ops; [$($d)* WSP $r]; $($rest)*) };
    (@w $ops:expr; [$($d:tt)*]; R $r:tt $($rest:tt)*) => { $crate::asm::sized!(@w $ops; [$($d)* W $r]; $($rest)*) };
    (@w $ops:expr; [$($d:tt)*]; $t:tt $($rest:tt)*) => { $crate::asm::sized!(@w $ops; [$($d)* $t]; $($rest)*) };
    (@w $ops:expr; [$($d:tt)*];) => { $crate::asm::asm!($ops; $($d)*) };
}

macro_rules! fsized {
    ($ops:expr, $fp:expr; $($t:tt)*) => {
        match $fp {
            $crate::asm::Fp::D => $crate::asm::fsized!(@d $ops; []; $($t)*),
            $crate::asm::Fp::S => $crate::asm::fsized!(@s $ops; []; $($t)*),
        }
    };
    (@d $ops:expr; [$($d:tt)*]; F $r:tt $($rest:tt)*) => { $crate::asm::fsized!(@d $ops; [$($d)* D $r]; $($rest)*) };
    (@d $ops:expr; [$($d:tt)*]; $t:tt $($rest:tt)*) => { $crate::asm::fsized!(@d $ops; [$($d)* $t]; $($rest)*) };
    (@d $ops:expr; [$($d:tt)*];) => { $crate::asm::asm!($ops; $($d)*) };
    (@s $ops:expr; [$($d:tt)*]; F $r:tt $($rest:tt)*) => { $crate::asm::fsized!(@s $ops; [$($d)* S $r]; $($rest)*) };
    (@s $ops:expr; [$($d:tt)*]; $t:tt $($rest:tt)*) => { $crate::asm::fsized!(@s $ops; [$($d)* $t]; $($rest)*) };
    (@s $ops:expr; [$($d:tt)*];) => { $crate::asm::asm!($ops; $($d)*) };
}

macro_rules! with_cond {
    ($cond:expr, $mac:ident!($($args:tt)*)) => {
        match $cond {
            Cond::Eq => $mac!(eq; $($args)*),
            Cond::Ne => $mac!(ne; $($args)*),
            Cond::Hs => $mac!(hs; $($args)*),
            Cond::Lo => $mac!(lo; $($args)*),
            Cond::Mi => $mac!(mi; $($args)*),
            Cond::Pl => $mac!(pl; $($args)*),
            Cond::Vs => $mac!(vs; $($args)*),
            Cond::Vc => $mac!(vc; $($args)*),
            Cond::Hi => $mac!(hi; $($args)*),
            Cond::Ls => $mac!(ls; $($args)*),
            Cond::Ge => $mac!(ge; $($args)*),
            Cond::Lt => $mac!(lt; $($args)*),
            Cond::Gt => $mac!(gt; $($args)*),
            Cond::Le => $mac!(le; $($args)*),
        }
    };
}

pub(crate) use {asm, fsized, sized};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cond {
    Eq,
    Ne,
    Hs,
    Lo,
    Mi,
    Pl,
    Vs,
    Vc,
    Hi,
    Ls,
    Ge,
    Lt,
    Gt,
    Le,
}

impl Cond {
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Hs => Self::Lo,
            Self::Lo => Self::Hs,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
            Self::Hi => Self::Ls,
            Self::Ls => Self::Hi,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp {
    S,
    D,
}

impl Fp {
    pub fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            32 => Some(Self::S),
            64 => Some(Self::D),
            _ => None,
        }
    }
}

pub fn new_ops() -> Ops {
    VecAssembler::new(0)
}

pub fn offset(ops: &Ops) -> usize {
    ops.offset().0
}

pub fn label(ops: &mut Ops) -> DynamicLabel {
    ops.new_dynamic_label()
}

pub fn bind(ops: &mut Ops, label: DynamicLabel) {
    asm!(ops; =>label);
}

pub fn b_cond(ops: &mut Ops, cond: Cond, target: DynamicLabel) {
    macro_rules! emit {
        ($c:ident; $ops:expr, $l:expr) => { asm!($ops; b.$c =>$l) };
    }

    with_cond!(cond, emit!(ops, target));
}

pub fn cset(ops: &mut Ops, rd: u8, cond: Cond) {
    macro_rules! emit {
        ($c:ident; $ops:expr, $d:expr) => { asm!($ops; cset W($d), $c) };
    }

    with_cond!(cond, emit!(ops, rd));
}

pub fn csel(ops: &mut Ops, wide: bool, rd: u8, rn: u8, rm: u8, cond: Cond) {
    macro_rules! emit {
        ($c:ident; $ops:expr, $w:expr, $d:expr, $n:expr, $m:expr) => {
            sized!($ops, $w; csel R($d), R($n), R($m), $c)
        };
    }

    with_cond!(cond, emit!(ops, wide, rd, rn, rm));
}

pub fn fcsel(ops: &mut Ops, fp: Fp, rd: u8, rn: u8, rm: u8, cond: Cond) {
    macro_rules! emit {
        ($c:ident; $ops:expr, $fp:expr, $d:expr, $n:expr, $m:expr) => {
            fsized!($ops, $fp; fcsel F($d), F($n), F($m), $c)
        };
    }

    with_cond!(cond, emit!(ops, fp, rd, rn, rm));
}

pub fn logical_encodable(wide: bool, value: u64) -> bool {
    if wide {
        encode_logical_immediate_64bit(value).is_some()
    } else {
        encode_logical_immediate_32bit(value as u32).is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logical {
    And,
    Ands,
    Orr,
    Eor,
}

pub fn logical_imm(
    ops: &mut Ops,
    operation: Logical,
    wide: bool,
    rd: u8,
    rn: u8,
    value: u64,
) -> bool {
    if !logical_encodable(wide, value) {
        return false;
    }

    if wide {
        match operation {
            Logical::And => asm!(ops; and XSP(rd), X(rn), value),
            Logical::Ands => asm!(ops; ands X(rd), X(rn), value),
            Logical::Orr => asm!(ops; orr XSP(rd), X(rn), value),
            Logical::Eor => asm!(ops; eor XSP(rd), X(rn), value),
        }
    } else {
        let value = value as u32;

        match operation {
            Logical::And => asm!(ops; and WSP(rd), W(rn), value),
            Logical::Ands => asm!(ops; ands W(rd), W(rn), value),
            Logical::Orr => asm!(ops; orr WSP(rd), W(rn), value),
            Logical::Eor => asm!(ops; eor WSP(rd), W(rn), value),
        }
    }

    true
}

pub fn arithmetic_encodable(value: u64) -> bool {
    value < 4096 || (value & 0xfff == 0 && value >> 12 < 4096)
}

pub fn addsub_imm(
    ops: &mut Ops,
    wide: bool,
    subtract: bool,
    flags: bool,
    rd: u8,
    rn: u8,
    imm: u64,
) {
    debug_assert!(arithmetic_encodable(imm));

    let (imm, high) = if imm < 4096 {
        (imm as u32, false)
    } else {
        ((imm >> 12) as u32, true)
    };

    match (subtract, flags, high) {
        (false, false, false) => sized!(ops, wide; add RSP(rd), RSP(rn), imm),
        (false, false, true) => sized!(ops, wide; add RSP(rd), RSP(rn), imm, lsl 12),
        (true, false, false) => sized!(ops, wide; sub RSP(rd), RSP(rn), imm),
        (true, false, true) => sized!(ops, wide; sub RSP(rd), RSP(rn), imm, lsl 12),
        (false, true, false) => sized!(ops, wide; adds R(rd), RSP(rn), imm),
        (false, true, true) => sized!(ops, wide; adds R(rd), RSP(rn), imm, lsl 12),
        (true, true, false) => sized!(ops, wide; subs R(rd), RSP(rn), imm),
        (true, true, true) => sized!(ops, wide; subs R(rd), RSP(rn), imm, lsl 12),
    }
}

pub fn mov_imm(ops: &mut Ops, wide: bool, rd: u8, value: u64) {
    let value = if wide { value } else { value & 0xffff_ffff };
    let wide = wide && value > 0xffff_ffff;
    let halves = if wide { 4 } else { 2 };
    let mask = if wide { u64::MAX } else { 0xffff_ffff };
    let half = |index: u32| ((value >> (index * 16)) & 0xffff) as u32;

    let zeros = (0..halves).filter(|&index| half(index) == 0).count();
    let ones = (0..halves).filter(|&index| half(index) == 0xffff).count();

    if zeros >= halves as usize - 1 {
        let index = (0..halves).find(|&index| half(index) != 0).unwrap_or(0);
        movz(ops, wide, rd, half(index), index * 16);
        return;
    }

    if ones >= halves as usize - 1 {
        let index = (0..halves)
            .find(|&index| half(index) != 0xffff)
            .unwrap_or(0);
        movn(ops, wide, rd, !half(index) & 0xffff, index * 16);
        return;
    }

    if logical_encodable(wide, value) {
        if wide {
            asm!(ops; orr XSP(rd), X(ZR), value);
        } else {
            asm!(ops; orr WSP(rd), W(ZR), value as u32);
        }

        return;
    }

    let inverted = ones > zeros;
    let mut first = true;

    for index in 0..halves {
        let part = half(index);
        let skip = if inverted { part == 0xffff } else { part == 0 };

        if skip {
            continue;
        }

        if first {
            if inverted {
                movn(ops, wide, rd, !part & 0xffff, index * 16);
            } else {
                movz(ops, wide, rd, part, index * 16);
            }

            first = false;
        } else {
            movk(ops, wide, rd, part, index * 16);
        }
    }

    debug_assert!(
        !first,
        "constant {value:#x} masked by {mask:#x} emitted nothing"
    );
}

fn movz(ops: &mut Ops, wide: bool, rd: u8, imm: u32, shift: u32) {
    match shift {
        0 => sized!(ops, wide; movz R(rd), imm),
        16 => sized!(ops, wide; movz R(rd), imm, lsl 16),
        32 => asm!(ops; movz X(rd), imm, lsl 32),
        _ => asm!(ops; movz X(rd), imm, lsl 48),
    }
}

fn movn(ops: &mut Ops, wide: bool, rd: u8, imm: u32, shift: u32) {
    match shift {
        0 => sized!(ops, wide; movn R(rd), imm),
        16 => sized!(ops, wide; movn R(rd), imm, lsl 16),
        32 => asm!(ops; movn X(rd), imm, lsl 32),
        _ => asm!(ops; movn X(rd), imm, lsl 48),
    }
}

fn movk(ops: &mut Ops, wide: bool, rd: u8, imm: u32, shift: u32) {
    match shift {
        0 => sized!(ops, wide; movk R(rd), imm),
        16 => sized!(ops, wide; movk R(rd), imm, lsl 16),
        32 => asm!(ops; movk X(rd), imm, lsl 32),
        _ => asm!(ops; movk X(rd), imm, lsl 48),
    }
}

pub fn ldst(ops: &mut Ops, load: bool, size: u32, rt: u8, rn: u8, offset: i64) -> bool {
    let scaled = offset >= 0 && offset % i64::from(size) == 0 && offset / i64::from(size) < 4096;
    let unscaled = (-256..256).contains(&offset);

    if scaled {
        let offset = offset as u32;

        match (load, size) {
            (true, 1) => asm!(ops; ldrb W(rt), [XSP(rn), offset]),
            (true, 2) => asm!(ops; ldrh W(rt), [XSP(rn), offset]),
            (true, 4) => asm!(ops; ldr W(rt), [XSP(rn), offset]),
            (true, _) => asm!(ops; ldr X(rt), [XSP(rn), offset]),
            (false, 1) => asm!(ops; strb W(rt), [XSP(rn), offset]),
            (false, 2) => asm!(ops; strh W(rt), [XSP(rn), offset]),
            (false, 4) => asm!(ops; str W(rt), [XSP(rn), offset]),
            (false, _) => asm!(ops; str X(rt), [XSP(rn), offset]),
        }
    } else if unscaled {
        let offset = offset as i32;

        match (load, size) {
            (true, 1) => asm!(ops; ldurb W(rt), [XSP(rn), offset]),
            (true, 2) => asm!(ops; ldurh W(rt), [XSP(rn), offset]),
            (true, 4) => asm!(ops; ldur W(rt), [XSP(rn), offset]),
            (true, _) => asm!(ops; ldur X(rt), [XSP(rn), offset]),
            (false, 1) => asm!(ops; sturb W(rt), [XSP(rn), offset]),
            (false, 2) => asm!(ops; sturh W(rt), [XSP(rn), offset]),
            (false, 4) => asm!(ops; stur W(rt), [XSP(rn), offset]),
            (false, _) => asm!(ops; stur X(rt), [XSP(rn), offset]),
        }
    } else {
        return false;
    }

    true
}

pub fn ldst_register(ops: &mut Ops, load: bool, size: u32, rt: u8, rn: u8, rm: u8) {
    match (load, size) {
        (true, 1) => asm!(ops; ldrb W(rt), [XSP(rn), X(rm)]),
        (true, 2) => asm!(ops; ldrh W(rt), [XSP(rn), X(rm)]),
        (true, 4) => asm!(ops; ldr W(rt), [XSP(rn), X(rm)]),
        (true, _) => asm!(ops; ldr X(rt), [XSP(rn), X(rm)]),
        (false, 1) => asm!(ops; strb W(rt), [XSP(rn), X(rm)]),
        (false, 2) => asm!(ops; strh W(rt), [XSP(rn), X(rm)]),
        (false, 4) => asm!(ops; str W(rt), [XSP(rn), X(rm)]),
        (false, _) => asm!(ops; str X(rt), [XSP(rn), X(rm)]),
    }
}

pub fn ldst_fp(ops: &mut Ops, load: bool, size: u32, rt: u8, rn: u8, offset: i64) -> bool {
    let scaled = offset >= 0 && offset % i64::from(size) == 0 && offset / i64::from(size) < 4096;
    let unscaled = (-256..256).contains(&offset);

    if scaled {
        let offset = offset as u32;

        match (load, size) {
            (true, 4) => asm!(ops; ldr S(rt), [XSP(rn), offset]),
            (true, 8) => asm!(ops; ldr D(rt), [XSP(rn), offset]),
            (true, _) => asm!(ops; ldr Q(rt), [XSP(rn), offset]),
            (false, 4) => asm!(ops; str S(rt), [XSP(rn), offset]),
            (false, 8) => asm!(ops; str D(rt), [XSP(rn), offset]),
            (false, _) => asm!(ops; str Q(rt), [XSP(rn), offset]),
        }
    } else if unscaled {
        let offset = offset as i32;

        match (load, size) {
            (true, 4) => asm!(ops; ldur S(rt), [XSP(rn), offset]),
            (true, 8) => asm!(ops; ldur D(rt), [XSP(rn), offset]),
            (true, _) => asm!(ops; ldur Q(rt), [XSP(rn), offset]),
            (false, 4) => asm!(ops; stur S(rt), [XSP(rn), offset]),
            (false, 8) => asm!(ops; stur D(rt), [XSP(rn), offset]),
            (false, _) => asm!(ops; stur Q(rt), [XSP(rn), offset]),
        }
    } else {
        return false;
    }

    true
}

pub fn finalize(ops: Ops) -> Result<Vec<u8>, String> {
    ops.finalize().map_err(|error| error.to_string())
}

pub fn branch_word(link: bool, from: usize, to: usize) -> Option<u32> {
    let displacement = to as i64 - from as i64;
    let units = displacement / 4;

    if displacement % 4 != 0 || !(-(1 << 25)..(1 << 25)).contains(&units) {
        return None;
    }

    let base = if link { 0x9400_0000 } else { 0x1400_0000 };
    Some(base | (units as u32 & 0x03ff_ffff))
}
