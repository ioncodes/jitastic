use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

use crate::{RegisterClass, VirtualRegister};

#[derive(Clone, Debug)]
pub struct MachineFunction<I> {
    pub name: String,
    pub instructions: Vec<I>,
    pub registers: Vec<RegisterClass>,
    pub comment: Option<String>,
    pub instruction_comments: BTreeMap<u32, String>,
}

impl<I> Default for MachineFunction<I> {
    fn default() -> Self {
        Self {
            name: String::new(),
            instructions: Vec::new(),
            registers: Vec::new(),
            comment: None,
            instruction_comments: BTreeMap::new(),
        }
    }
}

impl<I> MachineFunction<I> {
    pub fn new_register(&mut self, class: RegisterClass) -> VirtualRegister {
        let register = VirtualRegister(
            u32::try_from(self.registers.len()).expect("too many virtual registers"),
        );

        self.registers.push(class);

        register
    }

    pub fn clear(&mut self) {
        self.name.clear();
        self.instructions.clear();
        self.registers.clear();
        self.comment = None;
        self.instruction_comments.clear();
    }
}

impl<I: fmt::Display> fmt::Display for MachineFunction<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(comment) = &self.comment {
            for line in comment.lines() {
                writeln!(f, "; {line}")?;
            }
        }

        let name = if self.name.is_empty() {
            "anonymous"
        } else {
            &self.name
        };

        writeln!(f, "machine func {name} {{")?;

        let mut body = String::new();
        let mut lines = Vec::with_capacity(self.instructions.len());
        let mut comment_tab = 1;

        for instruction in &self.instructions {
            let start = body.len();

            write!(body, "  {instruction}")?;

            let line = start..body.len();

            comment_tab = comment_tab.max(line.len() / 8 + 1);
            lines.push(line);
        }

        for (index, line) in (0..).zip(lines) {
            let line = &body[line];
            f.write_str(line)?;

            if let Some(comment) = self.instruction_comments.get(&index) {
                for _ in line.len() / 8..comment_tab {
                    f.write_char('\t')?;
                }

                f.write_str("; ")?;

                for (part_index, part) in comment.lines().enumerate() {
                    if part_index != 0 {
                        f.write_str(" | ")?;
                    }

                    f.write_str(part)?;
                }
            }

            writeln!(f)?;
        }

        writeln!(f, "}}")
    }
}
