use crate::{Frontend, Function, FunctionBuilder, GuestMem, Optimizations};

#[derive(Debug)]
pub struct Block<'a> {
    pub function: &'a Function,
    pub instruction_count: usize,
    pub next_address: u64,
}

pub struct BlockBuilder<'a, F: Frontend> {
    frontend: &'a F,
    builder: FunctionBuilder<'a>,
    max_instructions: usize,
}

impl<'a, F: Frontend> BlockBuilder<'a, F> {
    pub fn new(frontend: &'a F, max_instructions: usize, optimizations: Optimizations) -> Self {
        assert!(max_instructions > 0, "instruction limit must be positive");

        Self {
            frontend,
            builder: FunctionBuilder::new(frontend.guest(), optimizations),
            max_instructions,
        }
    }

    pub fn build(&mut self, memory: &dyn GuestMem, entry_address: u64) -> Option<Block<'_>> {
        self.builder.reset();

        if self.builder.optimizations().known_pc {
            self.builder.assume_program_counter(entry_address);
        }

        self.frontend.begin_block(&mut self.builder, entry_address);

        let mut address = entry_address;
        let mut instruction_count = 0;

        while instruction_count < self.max_instructions {
            let Some(instruction) = self.frontend.decode(memory, address) else {
                break;
            };

            let size = self.frontend.size(&instruction);
            assert!(size > 0, "frontend returned a zero instruction size");

            let Some(last_address) = address.checked_add(u64::from(size) - 1) else {
                break;
            };

            let ends_block = self.frontend.ends_block(&instruction);

            if last_address == u64::MAX && !ends_block {
                break;
            }

            self.frontend
                .translate(&mut self.builder, &instruction, address);

            assert_eq!(
                self.builder.is_terminated(),
                ends_block,
                "frontend termination differs from ends_block"
            );

            instruction_count += 1;
            address = last_address.wrapping_add(1);

            if ends_block {
                break;
            }
        }

        if instruction_count == 0 {
            return None;
        }

        if !self.builder.is_terminated() {
            self.frontend.finish_block(&mut self.builder, address);
        }

        assert!(
            self.builder.is_terminated(),
            "frontend must finish the block with exit or jump"
        );

        #[cfg(feature = "verify-ir")]
        crate::verify(self.builder.function(), self.frontend.guest())
            .expect("frontend produced invalid GIR");

        Some(Block {
            function: self.builder.function(),
            instruction_count,
            next_address: address,
        })
    }
}
