use crate::{
    Call, Condition, Effects, Function, GuestLayout, HostFunctionId, HostFunctions, Instruction,
    InstructionId, Opcode, Slot, SlotSet, Type, Value,
};

#[derive(Debug)]
pub struct FunctionBuilder<'a> {
    layout: &'a GuestLayout,
    host: &'a HostFunctions,
    function: Function,
    cache: Vec<Option<Value>>,
    dirty: SlotSet,
}

impl<'a> FunctionBuilder<'a> {
    pub fn new(layout: &'a GuestLayout, host: &'a HostFunctions) -> Self {
        assert!(
            layout.slots.len() <= SlotSet::CAPACITY,
            "too many slots for SlotSet"
        );

        Self {
            layout,
            host,
            function: Function::default(),
            cache: vec![None; layout.slots.len()],
            dirty: SlotSet::empty(),
        }
    }

    pub fn reset(&mut self) {
        self.function.clear();
        self.cache.fill(None);
        self.dirty.clear();
    }

    pub fn function(&self) -> &Function {
        &self.function
    }

    pub fn is_terminated(&self) -> bool {
        self.function.is_terminated()
    }

    pub fn const_value(&self, value: Value) -> Option<u64> {
        self.function.const_value(value)
    }

    pub fn set_name(&mut self, name: impl Into<String>) {
        self.function.name = name.into();
    }

    pub fn set_comment(&mut self, comment: impl Into<String>) {
        self.function.comment = Some(comment.into());
    }

    pub fn comment(&mut self, instruction: impl Into<InstructionId>, comment: impl Into<String>) {
        let instruction = instruction.into();

        assert!(
            (instruction.0 as usize) < self.function.instructions.len(),
            "invalid instruction id"
        );

        self.function
            .instruction_comments
            .insert(instruction, comment.into());
    }

    fn push(&mut self, opcode: Opcode, ty: Type, args: [Value; 2], imm: u32) -> Value {
        let index = u32::try_from(self.function.instructions.len()).expect("too many instructions");

        assert_ne!(
            index,
            Value::NONE.0,
            "instruction index reserved for Value::NONE"
        );

        self.function.instructions.push(Instruction {
            opcode,
            ty,
            args,
            imm,
        });

        Value(index)
    }

    pub fn iconst(&mut self, ty: Type, value: u64) -> Value {
        assert!(ty.is_int_or_bool(), "expected integer or boolean type");

        let value = value & ty.mask();

        let imm = match ty {
            Type::I64 => {
                let index = u32::try_from(self.function.consts.len()).expect("too many constants");
                self.function.consts.push(value);
                index
            }
            _ => value as u32,
        };

        self.push(Opcode::Iconst, ty, [Value::NONE; 2], imm)
    }

    pub fn bconst(&mut self, value: bool) -> Value {
        self.iconst(Type::Bool, value.into())
    }

    pub fn get_state(&mut self, slot: Slot) -> Value {
        if let Some(cached) = self.cache[slot.index()] {
            return cached;
        }

        let ty = self.layout.slot(slot).ty;
        let value = self.push(Opcode::GetState, ty, [Value::NONE; 2], slot.0.into());

        self.cache[slot.index()] = Some(value);
        value
    }

    pub fn set_state(&mut self, slot: Slot, value: Value) {
        assert_eq!(
            self.layout.slot(slot).ty,
            self.function.value_type(value),
            "slot type mismatch"
        );

        self.cache[slot.index()] = Some(value);
        self.dirty.insert(slot);
    }

    fn write_back(&mut self) {
        for slot in std::mem::take(&mut self.dirty).iter() {
            let value = self.cache[slot.index()].expect("dirty slot has a cached value");

            self.push(
                Opcode::SetState,
                Type::Void,
                [value, Value::NONE],
                slot.0.into(),
            );
        }
    }

    pub fn binary(&mut self, opcode: Opcode, a: Value, b: Value) -> Value {
        assert!(opcode.is_binary(), "expected binary opcode");

        let ty = self.function.value_type(a);

        assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        assert!(
            ty.is_int() || (ty == Type::Bool && opcode.is_bitwise()),
            "invalid binary operand type"
        );

        let bits = ty.bits();
        let (ca, cb) = (self.const_value(a), self.const_value(b));

        if let (Some(x), Some(y)) = (ca, cb) {
            let result = opcode.eval(x, y, bits).expect("expected binary opcode");
            return self.iconst(ty, result);
        }

        let (a, b, cb) = if ca.is_some() && opcode.is_commutative() {
            (b, a, ca)
        } else {
            (a, b, cb)
        };

        match (opcode, cb) {
            (Opcode::Iadd | Opcode::Isub | Opcode::Bor | Opcode::Bxor, Some(0)) => return a,
            (opcode, Some(n)) if opcode.is_shift() && n % u64::from(bits) == 0 => return a,
            (Opcode::Band, Some(0)) => return b,
            (Opcode::Band, Some(mask)) if mask == ty.mask() => return a,
            (Opcode::Bor, Some(mask)) if mask == ty.mask() => return b,
            _ => {}
        }

        if a == b {
            match opcode {
                Opcode::Band | Opcode::Bor => return a,
                Opcode::Isub | Opcode::Bxor => return self.iconst(ty, 0),
                _ => {}
            }
        }

        self.push(opcode, ty, [a, b], 0)
    }

    pub fn iadd(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Iadd, a, b)
    }

    pub fn isub(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Isub, a, b)
    }

    pub fn band(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Band, a, b)
    }

    pub fn bor(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Bor, a, b)
    }

    pub fn bxor(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Bxor, a, b)
    }

    pub fn shl(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Shl, a, b)
    }

    pub fn lshr(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Lshr, a, b)
    }

    pub fn ashr(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Ashr, a, b)
    }

    pub fn rotr(&mut self, a: Value, b: Value) -> Value {
        self.binary(Opcode::Rotr, a, b)
    }

    pub fn bnot(&mut self, a: Value) -> Value {
        let ty = self.function.value_type(a);

        assert!(ty.is_int_or_bool(), "expected integer or boolean type");

        if let Some(value) = self.const_value(a) {
            return self.iconst(ty, !value);
        }

        self.push(Opcode::Bnot, ty, [a, Value::NONE], 0)
    }

    pub fn icmp(&mut self, condition: Condition, a: Value, b: Value) -> Value {
        let ty = self.function.value_type(a);

        assert_eq!(ty, self.function.value_type(b), "operand type mismatch");
        assert!(ty.is_int_or_bool(), "expected integer or boolean type");

        if let (Some(x), Some(y)) = (self.const_value(a), self.const_value(b)) {
            return self.bconst(condition.eval(x, y, ty.bits()));
        }

        self.push(Opcode::Icmp, Type::Bool, [a, b], condition as u32)
    }

    pub fn select(&mut self, condition: Value, a: Value, b: Value) -> Value {
        assert_eq!(
            self.function.value_type(condition),
            Type::Bool,
            "expected boolean condition"
        );

        let ty = self.function.value_type(a);

        assert_ne!(ty, Type::Void, "expected a value");
        assert_eq!(ty, self.function.value_type(b), "operand type mismatch");

        match self.const_value(condition) {
            Some(value) => return if value != 0 { a } else { b },
            None if a == b => return a,
            None => {}
        }

        self.push(Opcode::Select, ty, [a, b], condition.0)
    }

    pub fn load(&mut self, ty: Type, size: u32, address: Value) -> Value {
        assert!(
            self.function.value_type(address).is_int(),
            "expected integer address"
        );
        assert!(ty.is_int(), "expected integer load type");
        assert!(ty.is_valid_access_size(size), "invalid load size");

        self.push(Opcode::Load, ty, [address, Value::NONE], size)
    }

    pub fn store(&mut self, size: u32, address: Value, value: Value) {
        let ty = self.function.value_type(value);

        assert!(
            self.function.value_type(address).is_int(),
            "expected integer address"
        );
        assert!(ty.is_int(), "expected integer store type");
        assert!(ty.is_valid_access_size(size), "invalid store size");

        self.push(Opcode::Store, Type::Void, [address, value], size);
    }

    pub fn call(&mut self, function: HostFunctionId, arguments: &[Value]) -> Option<Value> {
        let host_function = self.host.get(function).expect("invalid host function");

        assert_eq!(
            arguments.len(),
            host_function.parameters.len(),
            "call argument count mismatch"
        );

        for (&argument, &ty) in arguments.iter().zip(&host_function.parameters) {
            assert_eq!(
                self.function.value_type(argument),
                ty,
                "call argument type mismatch"
            );
        }

        let return_type = host_function.return_type;
        let effects = host_function.effects;

        if effects != Effects::NONE {
            self.write_back();
        }

        let index = u32::try_from(self.function.calls.len()).expect("too many calls");
        let start =
            u32::try_from(self.function.call_arguments.len()).expect("too many call arguments");

        self.function.call_arguments.extend_from_slice(arguments);

        let end =
            u32::try_from(self.function.call_arguments.len()).expect("too many call arguments");

        self.function.calls.push(Call {
            function,
            arguments: start..end,
        });

        let value = self.push(Opcode::Call, return_type, [Value::NONE; 2], index);

        if effects.writes_state {
            self.cache.fill(None);
        }

        (return_type != Type::Void).then_some(value)
    }

    pub fn exit_if(&mut self, condition: Value) {
        assert_eq!(
            self.function.value_type(condition),
            Type::Bool,
            "expected boolean condition"
        );

        if self.const_value(condition) == Some(0) {
            return;
        }

        self.write_back();
        self.push(Opcode::ExitIf, Type::Void, [condition, Value::NONE], 0);
    }

    pub fn exit(&mut self) {
        self.write_back();
        self.push(Opcode::Exit, Type::Void, [Value::NONE; 2], 0);
    }
}
