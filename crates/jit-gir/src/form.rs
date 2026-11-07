use std::cell::RefCell;

use crate::{Frontend, Function, FunctionBuilder, GuestMem, Optimizations};

#[derive(Debug)]
pub struct Block<'a, L> {
    pub function: &'a Function,
    pub instruction_count: usize,
    pub next: L,
    pub pages: Vec<u64>,
}

struct PageRecorder<'a> {
    memory: &'a dyn GuestMem,
    pages: RefCell<Vec<u64>>,
}

impl GuestMem for PageRecorder<'_> {
    fn read(&self, address: u64, buffer: &mut [u8]) -> bool {
        if !self.memory.read(address, buffer) {
            return false;
        }

        let last = address.wrapping_add(buffer.len().saturating_sub(1) as u64);

        for address in [address, last] {
            if let Some(page) = self.memory.page(address) {
                self.pages.borrow_mut().push(page);
            }
        }

        true
    }

    fn page(&self, address: u64) -> Option<u64> {
        self.memory.page(address)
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

        let memory = PageRecorder {
            memory,
            pages: RefCell::new(Vec::new()),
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

        let mut pages = memory.pages.into_inner();
        pages.sort_unstable();
        pages.dedup();

        Some(Block {
            function: self.builder.function(),
            instruction_count,
            next: at,
            pages,
        })
    }
}
