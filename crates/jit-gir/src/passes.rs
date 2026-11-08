use crate::{Call, Function, InstructionId, Opcode, Simplified, Type, Value};

#[derive(Debug)]
pub struct Rewriter<'a> {
    source: &'a Function,
    output: &'a mut Function,
    map: Vec<Value>,
    changed: bool,
}

impl<'a> Rewriter<'a> {
    pub fn new(source: &'a Function, output: &'a mut Function) -> Self {
        output.clear();
        output.name.clone_from(&source.name);
        output.comment.clone_from(&source.comment);
        output.consts.clone_from(&source.consts);

        Self {
            source,
            output,
            map: vec![Value::NONE; source.instructions.len()],
            changed: false,
        }
    }

    pub fn source(&self) -> &'a Function {
        self.source
    }

    pub fn output(&self) -> &Function {
        self.output
    }

    pub fn map(&self, value: Value) -> Value {
        let mapped = self.map[value.index()];

        assert!(
            !mapped.is_none(),
            "{value} was dropped by an earlier rewrite"
        );

        match value {
            Value::Result(_) => mapped,
            Value::Flags(_) => Value::Flags(mapped.into()),
        }
    }

    pub fn mapped_args(&self, index: usize) -> [Value; 3] {
        let instruction = &self.source.instructions[index];
        let mut args = instruction.args;

        for arg in &mut args[..instruction.opcode.num_args()] {
            *arg = self.map(*arg);
        }

        args
    }

    pub fn copy(&mut self, index: usize) -> Value {
        let args = self.mapped_args(index);

        self.copy_with_args(index, args)
    }

    pub fn copy_with_args(&mut self, index: usize, args: [Value; 3]) -> Value {
        let source = self.source;
        let instruction = source.instructions[index];

        let imm = match instruction.opcode {
            Opcode::Select => InstructionId::from(self.map(instruction.select_cond())).0,
            opcode if opcode.is_call() => {
                let call = &source.calls[instruction.imm as usize];
                let arguments = source.call_args(call).expect("call arguments out of range");
                let start = u32::try_from(self.output.call_arguments.len())
                    .expect("too many call arguments");

                for &argument in arguments {
                    let argument = self.map(argument);
                    self.output.call_arguments.push(argument);
                }

                let end = u32::try_from(self.output.call_arguments.len())
                    .expect("too many call arguments");
                let index = u32::try_from(self.output.calls.len()).expect("too many calls");

                self.output.calls.push(Call {
                    function: call.function,
                    arguments: start..end,
                });

                index
            }
            _ => instruction.imm,
        };

        let value = self
            .output
            .push(instruction.opcode, instruction.ty, args, imm);

        if let Some(comment) = source
            .instruction_comments
            .get(&InstructionId(index as u32))
        {
            self.output
                .instruction_comments
                .insert(value.into(), comment.clone());
        }

        self.map[index] = value;
        value
    }

    pub fn replace(&mut self, index: usize, value: Value) {
        self.map[index] = value;
        self.changed = true;
    }

    pub fn skip(&mut self) {
        self.changed = true;
    }

    pub fn push(&mut self, opcode: Opcode, ty: Type, args: [Value; 3], imm: u32) -> Value {
        self.changed = true;
        self.output.push(opcode, ty, args, imm)
    }

    pub fn iconst(&mut self, ty: Type, value: u64) -> Value {
        self.changed = true;
        self.output.push_const(ty, value)
    }

    pub fn binary(&mut self, opcode: Opcode, a: Value, b: Value) -> Value {
        let ty = self.output.value_type(a);

        match self.output.simplify_binary(opcode, a, b) {
            Simplified::Value(value) => value,
            Simplified::Const(value) => self.iconst(ty, value),
            Simplified::Operands(a, b) => self.push(opcode, ty, [a, b, Value::NONE], 0),
        }
    }

    pub fn finish(self) -> bool {
        self.changed
    }
}
