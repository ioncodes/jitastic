use std::collections::HashMap;
use std::io::{Read, Write};
use std::mem::offset_of;

use jit_gir::{
    Condition, Effects, Frontend, FunctionBuilder, GuestLayout, GuestLayoutBuilder, GuestMem,
    HostFunctionId, HostFunctions, Opcode, Slot, Type,
};

pub const TAPE_SIZE: u32 = 65_536;

#[repr(C)]
#[derive(Default)]
pub struct Context {
    pointer: u32,
    pub pc: u64,
}

extern "C" fn write_byte(_: &mut Context, value: u32) {
    let _ = std::io::stdout().write_all(&[value as u8]);
}

extern "C" fn read_byte(_: &mut Context) -> u32 {
    let mut byte = [0];

    match std::io::stdin().read(&mut byte) {
        Ok(1) => byte[0].into(),
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Command {
    Move(Opcode),
    Add(Opcode),
    Output,
    Input,
    Loop { condition: Condition, target: u64 },
}

pub struct BrainfuckFrontend {
    targets: HashMap<u64, u64>,
    layout: GuestLayout,
    host_functions: HostFunctions,
    pointer: Slot,
    pc: Slot,
    write_byte: HostFunctionId,
    read_byte: HostFunctionId,
}

impl BrainfuckFrontend {
    pub fn new(program: &[u8]) -> Result<Self, String> {
        let mut targets = HashMap::new();
        let mut open = Vec::new();

        for (address, &byte) in (0u64..).zip(program) {
            match byte {
                b'[' => open.push(address),
                b']' => {
                    let start = open
                        .pop()
                        .ok_or_else(|| format!("unmatched ']' at command {address}"))?;
                    targets.insert(start, address + 1);
                    targets.insert(address, start + 1);
                }
                _ => {}
            }
        }

        if let Some(address) = open.pop() {
            return Err(format!("unmatched '[' at command {address}"));
        }

        let mut layout = GuestLayoutBuilder::new();
        let pointer = layout.add_slot("pointer", Type::I32, offset_of!(Context, pointer));
        let pc = layout.add_slot("pc", Type::I64, offset_of!(Context, pc));

        let effects = Effects {
            reads_state: true,
            ..Effects::NONE
        };

        let mut host_functions = HostFunctions::new();
        let write_byte = host_functions.register(
            "write_byte",
            write_byte as extern "C" fn(&mut Context, u32),
            effects,
        );
        let read_byte = host_functions.register(
            "read_byte",
            read_byte as extern "C" fn(&mut Context) -> u32,
            effects,
        );

        Ok(Self {
            targets,
            layout: layout.build(),
            host_functions,
            pointer,
            pc,
            write_byte,
            read_byte,
        })
    }
}

impl Frontend for BrainfuckFrontend {
    type Decoded = Command;

    fn layout(&self) -> &GuestLayout {
        &self.layout
    }

    fn host_functions(&self) -> &HostFunctions {
        &self.host_functions
    }

    fn decode(&self, memory: &dyn GuestMem, address: u64) -> Option<Command> {
        let mut byte = [0];

        if !memory.read(address, &mut byte) {
            return None;
        }

        let command = match byte[0] {
            b'>' => Command::Move(Opcode::Iadd),
            b'<' => Command::Move(Opcode::Isub),
            b'+' => Command::Add(Opcode::Iadd),
            b'-' => Command::Add(Opcode::Isub),
            b'.' => Command::Output,
            b',' => Command::Input,
            b'[' => Command::Loop {
                condition: Condition::Eq,
                target: *self.targets.get(&address)?,
            },
            b']' => Command::Loop {
                condition: Condition::Ne,
                target: *self.targets.get(&address)?,
            },
            _ => return None,
        };

        Some(command)
    }

    fn size(&self, _: &Command) -> u32 {
        1
    }

    fn ends_block(&self, instruction: &Command) -> bool {
        matches!(instruction, Command::Loop { .. })
    }

    fn begin_block(&self, builder: &mut FunctionBuilder, entry_address: u64) {
        builder.set_name(format!("brainfuck_{entry_address}"));
    }

    fn translate(&self, builder: &mut FunctionBuilder, instruction: &Command, address: u64) {
        let pointer = builder.get_state(self.pointer);

        match *instruction {
            Command::Move(opcode) => {
                let one = builder.iconst(Type::I32, 1);
                let next = builder.binary(opcode, pointer, one);
                let mask = builder.iconst(Type::I32, u64::from(TAPE_SIZE - 1));
                let next = builder.band(next, mask);
                builder.set_state(self.pointer, next);
            }
            Command::Add(opcode) => {
                let cell = builder.load(Type::I32, 1, pointer);
                let one = builder.iconst(Type::I32, 1);
                let next = builder.binary(opcode, cell, one);
                builder.store(1, pointer, next);
            }
            Command::Output => {
                let pc = builder.iconst(Type::I64, address);
                builder.set_state(self.pc, pc);
                let cell = builder.load(Type::I32, 1, pointer);
                builder.call(self.write_byte, &[cell]);
            }
            Command::Input => {
                let pc = builder.iconst(Type::I64, address);
                builder.set_state(self.pc, pc);
                let cell = builder
                    .call(self.read_byte, &[])
                    .expect("read_byte returns a value");
                builder.store(1, pointer, cell);
            }
            Command::Loop { condition, target } => {
                let cell = builder.load(Type::I32, 1, pointer);
                let zero = builder.iconst(Type::I32, 0);
                let taken = builder.icmp(condition, cell, zero);
                let target = builder.iconst(Type::I64, target);
                let fallthrough = builder.iconst(Type::I64, address + 1);
                let next = builder.select(taken, target, fallthrough);
                builder.comment(next, "Next command selected by the current cell");
                builder.set_state(self.pc, next);
                builder.exit();
            }
        }
    }

    fn finish_block(&self, builder: &mut FunctionBuilder, next_address: u64) {
        let next = builder.iconst(Type::I64, next_address);
        builder.set_state(self.pc, next);
        builder.exit();
    }
}
