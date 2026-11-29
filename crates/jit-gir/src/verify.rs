use std::fmt;

use crate::{
    Condition, FlagCondition, FloatCondition, Function, Guest, GuestLayout, Instruction, Opcode,
    SlotSet, Type, Value,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyError {
    pub instruction: u32,
    pub message: String,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GIR verify error at instruction {}: {}",
            self.instruction, self.message
        )
    }
}

impl std::error::Error for VerifyError {}

macro_rules! bail {
    ($($message:tt)+) => {
        return Err(format!($($message)+))
    };
}

pub fn verify(function: &Function, guest: &Guest) -> Result<(), VerifyError> {
    let layout = &guest.layout;

    check_limits(function, layout).map_err(|message| VerifyError {
        instruction: 0,
        message,
    })?;

    let last = function.instructions.len().saturating_sub(1);

    if !function.is_terminated() {
        return Err(VerifyError {
            instruction: last as u32,
            message: "function does not end in exit or jump".into(),
        });
    }

    let mut stored = SlotSet::empty();
    let mut deferred = None;

    for (index, instruction) in function.instructions.iter().enumerate() {
        check_instruction(
            function,
            guest,
            instruction,
            index,
            last,
            &mut stored,
            &mut deferred,
        )
        .map_err(|message| VerifyError {
            instruction: index as u32,
            message,
        })?;
    }

    Ok(())
}

fn check_limits(function: &Function, layout: &GuestLayout) -> Result<(), String> {
    if layout.slots.len() > SlotSet::CAPACITY {
        bail!("too many slots for SlotSet");
    }

    if layout.slots.iter().any(|slot| slot.ty == Type::Void) {
        bail!("slot cannot have type void");
    }

    if function.instructions.len() > u32::MAX as usize {
        bail!("too many instructions");
    }

    Ok(())
}

fn check_instruction(
    function: &Function,
    guest: &Guest,
    instruction: &Instruction,
    index: usize,
    last: usize,
    stored: &mut SlotSet,
    deferred: &mut Option<Value>,
) -> Result<(), String> {
    let layout = &guest.layout;
    let host = &guest.host_functions;
    let opcode = instruction.opcode;

    match opcode {
        Opcode::SetStateIf => {
            if deferred.is_some_and(|condition| condition != instruction.args[1]) {
                bail!("set_state_if conditions differ before the conditional instruction");
            }

            *deferred = Some(instruction.args[1]);
        }
        Opcode::CallIf | Opcode::ExitIf | Opcode::JumpIf => {
            if deferred.is_some_and(|condition| condition != instruction.args[0]) {
                bail!("set_state_if condition differs from {opcode}");
            }

            *deferred = None;
        }
        _ if deferred.is_some() && !opcode.is_pure() => {
            bail!("set_state_if must directly precede a conditional call, exit or jump");
        }
        _ => {}
    }

    let unused_args = &instruction.args[opcode.num_args()..];

    if unused_args.iter().any(|value| !value.is_none()) {
        bail!("{opcode} has an unexpected operand");
    }

    let call_site = if opcode.is_call() {
        let Some(call) = function.calls.get(instruction.imm as usize) else {
            bail!("call index out of range");
        };

        let Some(host_function) = host.get(call.function) else {
            bail!("host function index out of range");
        };

        let Some(arguments) = function.call_args(call) else {
            bail!("call arguments out of range");
        };

        Some((host_function, arguments))
    } else {
        None
    };

    for (operand, value) in instruction.operands(function).enumerate() {
        if value.is_none() || value.index() >= index {
            bail!("{opcode} operand {operand} is not defined before use");
        }

        if matches!(value, crate::Value::Flags(_))
            && !function.instruction(value).opcode.supports_flags()
        {
            bail!("unsupported flag producer");
        }

        if !function.instruction(value).has_result() {
            bail!("{opcode} operand {operand} ({value}) has no value");
        }
    }

    let ty = |operand: usize| function.value_type(instruction.args[operand]);

    match opcode {
        Opcode::StateAddress => {
            if instruction.ty != Type::I64 || instruction.imm != 0 {
                bail!("state_address must produce an i64 without an immediate");
            }
        }
        Opcode::Iconst => {
            if !instruction.ty.is_int_or_bool() {
                bail!("iconst of {}", instruction.ty);
            }

            if instruction.ty == Type::I64 {
                if instruction.imm as usize >= function.consts.len() {
                    bail!("iconst.i64 constant index out of range");
                }
            } else if u64::from(instruction.imm) & !instruction.ty.mask() != 0 {
                bail!("iconst value does not fit {}", instruction.ty);
            }
        }
        Opcode::GetState => {
            let Some(slot) = layout.slots.get(instruction.imm as usize) else {
                bail!("slot out of range");
            };

            if instruction.ty != slot.ty {
                bail!("get_state type differs from the slot type");
            }

            if stored.contains(instruction.slot()) {
                bail!("get_state of {} after set_state", slot.name);
            }
        }
        Opcode::SetState | Opcode::SetStateIf => {
            let Some(slot) = layout.slots.get(instruction.imm as usize) else {
                bail!("slot out of range");
            };

            if instruction.ty != Type::Void || ty(0) != slot.ty {
                bail!("{opcode} type mismatch");
            }

            if opcode == Opcode::SetStateIf && ty(1) != Type::Bool {
                bail!("set_state_if condition must be boolean");
            }

            stored.insert(instruction.slot());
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
            let valid_type = if opcode.is_bitwise() {
                instruction.ty.is_int_or_bool()
            } else {
                instruction.ty.is_int()
            };

            if !valid_type || ty(0) != instruction.ty || ty(1) != instruction.ty {
                bail!("{opcode} type mismatch");
            }
        }
        Opcode::Fcmp => {
            if FloatCondition::try_from(instruction.imm).is_err()
                || instruction.ty != Type::Bool
                || !ty(0).is_float()
                || ty(0) != ty(1)
            {
                bail!("fcmp type or condition mismatch");
            }
        }
        Opcode::Fma | Opcode::Fms => {
            if !instruction.ty.is_float()
                || ty(0) != instruction.ty
                || ty(1) != instruction.ty
                || ty(2) != instruction.ty
            {
                bail!("fma type mismatch");
            }

            if instruction.imm != 0 {
                bail!("{opcode} has an unexpected immediate");
            }
        }
        Opcode::Bitcast
        | Opcode::Fconvert
        | Opcode::Fsqrt
        | Opcode::FfromSint
        | Opcode::FtoSintSat => {
            if !opcode.converts(ty(0), instruction.ty) {
                bail!("{opcode} type mismatch");
            }
        }
        Opcode::Fadd | Opcode::Fsub | Opcode::Fmul | Opcode::Fdiv | Opcode::Fmin | Opcode::Fmax => {
            if !(instruction.ty.is_float() || instruction.ty.is_vector())
                || ty(0) != instruction.ty
                || ty(1) != instruction.ty
            {
                bail!("{opcode} type mismatch");
            }
        }
        Opcode::Shuffle => {
            if instruction.ty != Type::F32X4
                || !matches!(ty(0), Type::F32 | Type::F32X4)
                || !matches!(ty(1), Type::F32 | Type::F32X4)
                || instruction.imm > u32::from(u8::MAX)
            {
                bail!("shuffle type or selector mismatch");
            }
        }
        Opcode::ExtractLane => {
            if instruction.ty != Type::F32 || ty(0) != Type::F32X4 || instruction.imm >= 4 {
                bail!("extract_lane type or lane mismatch");
            }
        }
        Opcode::Bswap => {
            if !instruction.ty.is_int()
                || ty(0) != instruction.ty
                || !instruction.ty.is_valid_access_size(instruction.imm)
            {
                bail!("invalid byte swap width");
            }
        }
        Opcode::Iadc | Opcode::Isbc => {
            if !instruction.ty.is_int()
                || ty(0) != instruction.ty
                || ty(1) != instruction.ty
                || ty(2) != Type::Bool
            {
                bail!("{opcode} type mismatch");
            }

            if instruction.imm != 0 {
                bail!("{opcode} has an unexpected immediate");
            }
        }
        Opcode::Bnot => {
            if !instruction.ty.is_int_or_bool() || ty(0) != instruction.ty {
                bail!("bnot type mismatch");
            }
        }
        Opcode::Zext | Opcode::Sext | Opcode::Trunc => {
            let (narrow, wide) = if opcode == Opcode::Trunc {
                (instruction.ty, ty(0))
            } else {
                (ty(0), instruction.ty)
            };

            if !narrow.is_int() || !wide.is_int() || narrow.bits() >= wide.bits() {
                bail!("{opcode} width mismatch");
            }
        }
        Opcode::SextInReg => {
            if !matches!(instruction.ty, Type::I32 | Type::I64)
                || ty(0) != instruction.ty
                || !matches!(instruction.imm, 8 | 16 | 32)
                || instruction.imm >= instruction.ty.bits()
            {
                bail!("invalid in-register sign extension");
            }
        }
        Opcode::Clz => {
            if !instruction.ty.is_int() || ty(0) != instruction.ty {
                bail!("clz type mismatch");
            }
        }
        Opcode::Icmp => {
            if Condition::try_from(instruction.imm).is_err() {
                bail!("bad condition code");
            }

            if instruction.ty != Type::Bool || !ty(0).is_int_or_bool() || ty(0) != ty(1) {
                bail!("icmp type mismatch");
            }
        }
        Opcode::TestFlags => {
            if FlagCondition::try_from(instruction.imm).is_err() {
                bail!("bad flag condition");
            }

            if instruction.ty != Type::Bool || ty(0) != Type::Flags {
                bail!("test_flags type mismatch");
            }
        }
        Opcode::Select => {
            if instruction.ty == Type::Void
                || function.value_type(instruction.select_cond()) != Type::Bool
                || ty(0) != instruction.ty
                || ty(1) != instruction.ty
            {
                bail!("select type mismatch");
            }
        }
        Opcode::Load | Opcode::Store | Opcode::LoadHost | Opcode::StoreHost => {
            let host = matches!(opcode, Opcode::LoadHost | Opcode::StoreHost);
            let value_type = if matches!(opcode, Opcode::Load | Opcode::LoadHost) {
                instruction.ty
            } else {
                ty(1)
            };

            if !ty(0).is_int()
                || !(value_type.is_int()
                    || host && (value_type.is_float() || value_type.is_vector()))
                || (matches!(opcode, Opcode::Store | Opcode::StoreHost)
                    && instruction.ty != Type::Void)
            {
                bail!("{opcode} type mismatch");
            }

            let valid = if host {
                value_type.is_valid_host_access(instruction.imm)
            } else {
                value_type.is_valid_access_size(instruction.imm)
            };

            if !valid {
                bail!("{opcode} of {} bytes into {value_type}", instruction.imm);
            }
        }
        Opcode::Call | Opcode::CallIf => {
            if opcode == Opcode::CallIf && ty(0) != Type::Bool {
                bail!("conditional call requires a boolean condition");
            }
            let (host_function, arguments) = call_site.expect("call site was checked above");

            if arguments.len() != host_function.parameters.len() {
                bail!("call argument count mismatch");
            }

            for (&argument, &expected) in arguments.iter().zip(&host_function.parameters) {
                if function.value_type(argument) != expected {
                    bail!("call argument type mismatch");
                }
            }

            if instruction.ty != host_function.return_type {
                bail!("call return type mismatch");
            }

            *stored = stored.difference(host_function.effects.writes);
        }
        opcode if opcode.is_terminator() && index != last => {
            bail!("{opcode} is not the last instruction")
        }
        Opcode::JumpIndirect | Opcode::JumpReturn => {
            if instruction.imm != 0 {
                bail!("{opcode} has an unexpected immediate");
            }

            if instruction.ty != Type::Void {
                bail!("{opcode} cannot produce a value");
            }

            if !matches!(ty(0), Type::I32 | Type::I64) {
                bail!("{opcode} target must be an integer location key");
            }
        }
        Opcode::JumpIf | Opcode::Jump | Opcode::PushReturn => {
            if function.jump_target(instruction).is_none() {
                bail!("jump target index out of range");
            }

            if instruction.ty != Type::Void {
                bail!("{opcode} cannot produce a value");
            }

            if opcode == Opcode::JumpIf && ty(0) != Type::Bool {
                bail!("jump_if condition must be boolean");
            }
        }
        Opcode::ExitIf | Opcode::Exit => {
            if instruction.imm != 0 {
                bail!("{opcode} has an unexpected immediate");
            }

            if instruction.ty != Type::Void {
                bail!("{opcode} cannot produce a value");
            }

            if opcode == Opcode::ExitIf && ty(0) != Type::Bool {
                bail!("exit_if condition must be boolean");
            }
        }
    }

    Ok(())
}
