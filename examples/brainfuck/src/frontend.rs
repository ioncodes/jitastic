use std::collections::HashMap;
use std::io::{Read, Write};
use std::mem::offset_of;

use jitastic::jit_gir::{
    Condition, Effects, Endian, Frontend, FunctionBuilder, Guest, GuestLayoutBuilder, GuestMem,
    GuestMemory, HostFunctionId, HostFunctions, Opcode, Slot, SlotSet, Type,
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
    guest: Guest,
    pointer: Slot,
    pc: Slot,
    end: u64,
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
            reads: SlotSet::all(),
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

        let guest = Guest {
            layout: layout.build(),
            host_functions,
            memory: Some(GuestMemory {
                endian: Endian::Little,
                address_bits: TAPE_SIZE.trailing_zeros() as u8,
            }),
        };

        Ok(Self {
            targets,
            guest,
            pointer,
            pc,
            end: program.len() as u64,
            write_byte,
            read_byte,
        })
    }

    pub fn end(&self) -> u64 {
        self.end
    }

    pub fn pointer(&self) -> Slot {
        self.pointer
    }

    fn exit_at(&self, builder: &mut FunctionBuilder, at: u64) {
        let pc = builder.iconst(Type::I64, at);
        builder.set_state(self.pc, pc);
        builder.exit();
    }
}

impl Frontend for BrainfuckFrontend {
    type State = Context;
    type Location = u64;
    type Decoded = Command;

    fn guest(&self) -> &Guest {
        &self.guest
    }

    fn decode(&self, memory: &dyn GuestMem, at: u64) -> Option<Command> {
        let mut byte = [0];

        if !memory.read(at, &mut byte) {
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
                target: *self.targets.get(&at)?,
            },
            b']' => Command::Loop {
                condition: Condition::Ne,
                target: *self.targets.get(&at)?,
            },
            _ => return None,
        };

        Some(command)
    }

    fn next(&self, at: u64, _: &Command) -> Option<u64> {
        at.checked_add(1)
    }

    fn ends_block(&self, instruction: &Command) -> bool {
        matches!(instruction, Command::Loop { .. })
    }

    fn begin_block(&mut self, builder: &mut FunctionBuilder, at: u64) {
        builder.set_name(format!("brainfuck_{at}"));
        builder.assume(self.pc, at);
    }

    fn translate(&mut self, builder: &mut FunctionBuilder, instruction: &Command, at: u64) {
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
                let pc = builder.iconst(Type::I64, at);
                builder.set_state(self.pc, pc);
                let cell = builder.load(Type::I32, 1, pointer);
                builder.call(self.write_byte, &[cell]);
            }
            Command::Input => {
                let pc = builder.iconst(Type::I64, at);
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
                builder.comment(taken, "Whether the loop branch is taken");
                let fallthrough = at + 1;

                if target >= self.end {
                    let pc = builder.iconst(Type::I64, target);
                    builder.set_state(self.pc, pc);
                    builder.exit_if(taken);
                    self.finish_block(builder, fallthrough);
                } else if fallthrough >= self.end {
                    builder.jump_if(taken, target);
                    self.exit_at(builder, fallthrough);
                } else {
                    builder.branch(taken, target, fallthrough);
                }
            }
        }
    }

    fn finish_block(&mut self, builder: &mut FunctionBuilder, next: u64) {
        if next >= self.end {
            self.exit_at(builder, next);
        } else {
            builder.jump(next);
        }
    }

    fn write_location(&self, state: &mut Context, at: u64) {
        state.pc = at;
    }
}
