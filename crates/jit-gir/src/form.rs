use std::cell::RefCell;

use crate::{CodeDependency, Frontend, Function, FunctionBuilder, GuestMem, Optimizations};

#[derive(Debug)]
pub struct Block<'a, L> {
    pub function: &'a Function,
    pub instruction_count: usize,
    pub next: L,
    pub dependencies: Vec<CodeDependency>,
}

struct CodeRecorder<'a> {
    memory: &'a dyn GuestMem,
    dependencies: RefCell<Vec<CodeDependency>>,
}

impl GuestMem for CodeRecorder<'_> {
    fn read(&self, address: u64, buffer: &mut [u8]) -> bool {
        if buffer.is_empty() {
            return self.memory.read(address, buffer);
        }

        if address.checked_add(buffer.len() as u64 - 1).is_none()
            || !self.memory.read(address, buffer)
        {
            return false;
        }

        self.memory
            .code_dependencies(address, buffer.len(), &mut self.dependencies.borrow_mut());

        true
    }

    fn code_dependencies(&self, address: u64, length: usize, output: &mut Vec<CodeDependency>) {
        self.memory.code_dependencies(address, length, output);
    }
}

pub struct BlockBuilder<F: Frontend> {
    frontend: F,
    builder: FunctionBuilder,
    max_instructions: usize,
}

impl<F: Frontend> BlockBuilder<F> {
    pub fn new(frontend: F, max_instructions: usize, optimizations: Optimizations) -> Self {
        assert!(max_instructions > 0, "instruction limit must be positive");

        let builder = FunctionBuilder::new(frontend.guest(), optimizations);

        Self {
            frontend,
            builder,
            max_instructions,
        }
    }

    pub fn frontend(&self) -> &F {
        &self.frontend
    }

    pub fn build(
        &mut self,
        memory: &dyn GuestMem,
        entry: F::Location,
    ) -> Option<Block<'_, F::Location>> {
        self.builder.reset();
        self.frontend.begin_block(&mut self.builder, entry);

        let memory = CodeRecorder {
            memory,
            dependencies: RefCell::new(Vec::new()),
        };
        let mut at = entry;
        let mut instruction_count = 0;

        while instruction_count < self.max_instructions {
            let Some(instruction) = self.frontend.decode(&memory, at) else {
                break;
            };

            let next = self.frontend.next(at, &instruction);
            let ends_block = self.frontend.ends_block(&instruction);

            if next.is_none() && !ends_block {
                break;
            }

            self.frontend.translate(&mut self.builder, &instruction, at);

            assert_eq!(
                self.builder.is_terminated(),
                ends_block,
                "frontend termination differs from ends_block"
            );

            instruction_count += 1;

            if let Some(next) = next {
                at = next;
            }

            if ends_block {
                break;
            }
        }

        if instruction_count == 0 {
            return None;
        }

        if !self.builder.is_terminated() {
            self.frontend.finish_block(&mut self.builder, at);
        }

        assert!(
            self.builder.is_terminated(),
            "frontend must finish the block with exit or jump"
        );

        #[cfg(feature = "verify-ir")]
        crate::verify(self.builder.function(), self.frontend.guest())
            .expect("frontend produced invalid GIR");

        let mut dependencies = memory.dependencies.into_inner();
        dependencies.sort_unstable();
        dependencies.dedup();

        Some(Block {
            function: self.builder.function(),
            instruction_count,
            next: at,
            dependencies,
        })
    }
}
