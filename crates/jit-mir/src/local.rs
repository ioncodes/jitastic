use std::fmt;
use std::ops::Range;

use crate::{
    MachineFunction, MachineInstruction, Operand, PhysicalRegister, RegisterClass, RegisterSet,
    VirtualRegister,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edit {
    Move {
        from: PhysicalRegister,
        to: PhysicalRegister,
    },
    Spill {
        from: PhysicalRegister,
        slot: u32,
    },
    Reload {
        slot: u32,
        to: PhysicalRegister,
    },
}

#[derive(Clone, Debug)]
struct InstructionAllocation {
    registers: Range<usize>,
    edits: Range<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Allocation {
    instructions: Vec<InstructionAllocation>,
    registers: Vec<PhysicalRegister>,
    edits: Vec<Edit>,
    spill_slots: Vec<RegisterClass>,
}

impl Allocation {
    pub fn clear(&mut self) {
        self.instructions.clear();
        self.registers.clear();
        self.edits.clear();
        self.spill_slots.clear();
    }

    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    pub fn registers(&self, instruction: usize) -> &[PhysicalRegister] {
        &self.registers[self.instructions[instruction].registers.clone()]
    }

    pub fn edits(&self, instruction: usize) -> &[Edit] {
        &self.edits[self.instructions[instruction].edits.clone()]
    }

    pub fn spill_slots(&self) -> &[RegisterClass] {
        &self.spill_slots
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationError {
    pub instruction: Option<usize>,
    pub message: String,
}

impl fmt::Display for AllocationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.instruction {
            Some(index) => write!(
                f,
                "MIR allocation error at instruction {index}: {}",
                self.message
            ),
            None => write!(f, "MIR allocation error: {}", self.message),
        }
    }
}

impl std::error::Error for AllocationError {}

#[derive(Default)]
pub struct LocalAllocator {
    operands: Vec<Operand>,
    ranges: Vec<Range<usize>>,
    definitions: Vec<Option<usize>>,
    last_use: Vec<Option<usize>>,
    crossing: Vec<RegisterSet>,
    clobbering: Vec<(usize, RegisterSet)>,
    available: Vec<PhysicalRegister>,
    owners: Vec<Option<VirtualRegister>>,
    locations: Vec<Option<usize>>,
    spills: Vec<Option<u32>>,
    free_spills: [Vec<u32>; RegisterClass::ALL.len()],
    assignments: Vec<Option<usize>>,
    inputs: Vec<Option<VirtualRegister>>,
    outputs: Vec<bool>,
    current: Option<usize>,
}

impl LocalAllocator {
    pub fn allocate<I: MachineInstruction>(
        &mut self,
        function: &MachineFunction<I>,
        available: &[PhysicalRegister],
        allocation: &mut Allocation,
    ) -> Result<(), AllocationError> {
        allocation.clear();

        self.prepare(function, available)?;

        self.allocate_inner(function, allocation)
            .inspect_err(|_| allocation.clear())
    }

    fn error(&self, message: impl Into<String>) -> AllocationError {
        AllocationError {
            instruction: self.current,
            message: message.into(),
        }
    }

    fn prepare<I: MachineInstruction>(
        &mut self,
        function: &MachineFunction<I>,
        available: &[PhysicalRegister],
    ) -> Result<(), AllocationError> {
        self.current = None;

        let mut available_set = RegisterSet::empty();

        for &physical in available {
            if available_set.contains(physical) {
                return Err(self.error(format!("duplicate physical register {physical}")));
            }

            available_set.insert(physical);
        }

        self.available.clear();
        self.available.extend_from_slice(available);

        self.operands.clear();
        self.ranges.clear();
        self.definitions.clear();
        self.definitions.resize(function.registers.len(), None);
        self.last_use.clear();
        self.last_use.resize(function.registers.len(), None);
        self.clobbering.clear();

        for (index, instruction) in function.instructions.iter().enumerate() {
            self.current = Some(index);

            let start = self.operands.len();
            instruction.operands(|operand| self.operands.push(operand));
            let end = self.operands.len();

            let mut seen_definition = false;

            for position in start..end {
                let operand = self.operands[position];
                let register = operand.register();
                let earlier = &self.operands[start..position];

                let Some(&class) = function.registers.get(register.index()) else {
                    return Err(self.error(format!("unknown virtual register {register}")));
                };

                if let Some(physical) = operand.fixed_register() {
                    if physical.class() != class || !available_set.contains(physical) {
                        return Err(self.error(format!(
                            "fixed register {physical} is unavailable or has the wrong class"
                        )));
                    }

                    if earlier.iter().any(|previous| {
                        previous.is_use() == operand.is_use()
                            && previous.fixed_register() == Some(physical)
                            && (!operand.is_use() || previous.register() != register)
                    }) {
                        return Err(self.error(format!("conflicting constraints for {physical}")));
                    }
                }

                if operand.is_use() {
                    if seen_definition || self.definitions[register.index()].is_none() {
                        return Err(self.error(format!(
                            "{register} must be defined before use, and uses must precede definitions"
                        )));
                    }

                    self.last_use[register.index()] = Some(index);
                } else {
                    seen_definition = true;

                    if self.definitions[register.index()].is_some() {
                        return Err(self.error(format!("{register} has multiple definitions")));
                    }

                    if let Operand::Reuse { input, .. } = operand {
                        if !earlier.get(input).is_some_and(|input| {
                            input.is_use() && function.registers[input.register().index()] == class
                        }) {
                            return Err(
                                self.error("reuse must name an earlier input of the same class")
                            );
                        }

                        if earlier.iter().any(|operand| {
                            matches!(operand, Operand::Reuse { input: previous, .. } if *previous == input)
                        }) {
                            return Err(self.error("multiple definitions reuse the same input"));
                        }
                    }

                    self.definitions[register.index()] = Some(index);
                }
            }

            self.ranges.push(start..end);

            let clobbers = instruction.clobbers();

            if !clobbers.is_empty() {
                self.clobbering.push((index, clobbers));
            }
        }

        self.crossing.clear();
        self.crossing
            .resize(function.registers.len(), RegisterSet::empty());

        for register in 0..function.registers.len() {
            let (Some(definition), Some(last)) =
                (self.definitions[register], self.last_use[register])
            else {
                continue;
            };

            let first = self
                .clobbering
                .partition_point(|&(index, _)| index <= definition);
            let end = self.clobbering.partition_point(|&(index, _)| index < last);

            for &(_, clobbers) in &self.clobbering[first..end] {
                self.crossing[register] |= clobbers;
            }
        }

        for range in self.ranges.iter().rev() {
            for position in range.clone() {
                if let Operand::Reuse { register, input } = self.operands[position] {
                    let source = self.operands[range.start + input].register();
                    let crossing = self.crossing[register.index()];

                    self.crossing[source.index()] |= crossing;
                }
            }
        }

        self.owners.clear();
        self.owners.resize(available.len(), None);
        self.locations.clear();
        self.locations.resize(function.registers.len(), None);
        self.spills.clear();
        self.spills.resize(function.registers.len(), None);

        for free in &mut self.free_spills {
            free.clear();
        }

        self.inputs.resize(available.len(), None);
        self.outputs.resize(available.len(), false);

        Ok(())
    }

    fn evict(
        &mut self,
        position: usize,
        allocation: &mut Allocation,
    ) -> Result<(), AllocationError> {
        let Some(register) = self.owners[position] else {
            return Ok(());
        };

        if self.spills[register.index()].is_none() {
            let physical = self.available[position];

            let slot = match self.free_spills[physical.class().index()].pop() {
                Some(slot) => slot,
                None => {
                    let slot = u32::try_from(allocation.spill_slots.len())
                        .map_err(|_| self.error("too many spill slots"))?;

                    allocation.spill_slots.push(physical.class());

                    slot
                }
            };

            allocation.edits.push(Edit::Spill {
                from: physical,
                slot,
            });

            self.spills[register.index()] = Some(slot);
        }

        self.owners[position] = None;
        self.locations[register.index()] = None;

        Ok(())
    }

    fn install(&mut self, register: VirtualRegister, position: usize) {
        if let Some(previous) = self.locations[register.index()] {
            self.owners[previous] = None;
        }

        self.owners[position] = Some(register);
        self.locations[register.index()] = Some(position);
    }

    fn define(
        &mut self,
        register: VirtualRegister,
        position: usize,
        offset: usize,
        allocation: &mut Allocation,
    ) -> Result<(), AllocationError> {
        self.evict(position, allocation)?;
        self.install(register, position);
        self.outputs[position] = true;
        self.assignments[offset] = Some(position);

        Ok(())
    }

    fn choose(
        &self,
        class: RegisterClass,
        protect_inputs: bool,
        avoid: RegisterSet,
    ) -> Result<usize, AllocationError> {
        let mut best = None;
        let mut best_key = (false, false, 0);

        for (position, &physical) in self.available.iter().enumerate() {
            if physical.class() != class || self.outputs[position] {
                continue;
            }

            if protect_inputs && self.inputs[position].is_some() {
                continue;
            }

            let (free, last_use) = match self.owners[position] {
                None => (true, usize::MAX),
                Some(register) => (false, self.last_use[register.index()].unwrap_or(0)),
            };

            let key = (free, !avoid.contains(physical), last_use);

            if best.is_none() || key > best_key {
                best = Some(position);
                best_key = key;
            }
        }

        best.ok_or_else(|| {
            self.error(format!(
                "not enough {class:?} registers for the instruction's constraints"
            ))
        })
    }

    fn place_input(
        &mut self,
        register: VirtualRegister,
        position: usize,
        keep: bool,
        allocation: &mut Allocation,
    ) -> Result<(), AllocationError> {
        if self.inputs[position].is_some_and(|input| input != register) {
            return Err(self.error("fixed inputs require the same physical register"));
        }

        if self.owners[position] != Some(register) {
            self.evict(position, allocation)?;

            let to = self.available[position];

            match self.locations[register.index()] {
                Some(source) => allocation.edits.push(Edit::Move {
                    from: self.available[source],
                    to,
                }),
                None => {
                    let slot = self.spills[register.index()].ok_or_else(|| {
                        self.error(format!("{register} has no available definition"))
                    })?;

                    allocation.edits.push(Edit::Reload { slot, to });
                }
            }

            if !keep {
                self.install(register, position);
            }
        }

        self.inputs[position] = Some(register);

        Ok(())
    }

    fn release(&mut self, register: VirtualRegister, class: RegisterClass) {
        if let Some(position) = self.locations[register.index()].take() {
            self.owners[position] = None;
        }

        if let Some(slot) = self.spills[register.index()].take() {
            self.free_spills[class.index()].push(slot);
        }
    }

    fn allocate_inner<I: MachineInstruction>(
        &mut self,
        function: &MachineFunction<I>,
        allocation: &mut Allocation,
    ) -> Result<(), AllocationError> {
        for (index, instruction) in function.instructions.iter().enumerate() {
            self.current = Some(index);

            let range = self.ranges[index].clone();
            let edit_start = allocation.edits.len();

            self.assignments.clear();
            self.assignments.resize(range.len(), None);
            self.inputs.fill(None);
            self.outputs.fill(false);

            let clobbers = instruction.clobbers();

            for offset in 0..range.len() {
                if let Operand::FixedUse { register, physical } =
                    self.operands[range.start + offset]
                {
                    let position = self
                        .available
                        .iter()
                        .position(|&candidate| candidate == physical)
                        .unwrap();

                    let live_after =
                        self.last_use[register.index()].is_some_and(|last| last > index);
                    let preserved = self.locations[register.index()]
                        .is_some_and(|source| !clobbers.contains(self.available[source]));

                    self.place_input(register, position, live_after && preserved, allocation)?;
                    self.assignments[offset] = Some(position);
                }
            }

            for offset in 0..range.len() {
                if let Operand::Use(register) = self.operands[range.start + offset] {
                    let position = match self.locations[register.index()] {
                        Some(position) => position,
                        None => self.choose(
                            function.registers[register.index()],
                            true,
                            self.crossing[register.index()],
                        )?,
                    };

                    self.place_input(register, position, false, allocation)?;
                    self.assignments[offset] = Some(position);
                }
            }

            for position in 0..self.available.len() {
                if clobbers.contains(self.available[position])
                    && let Some(register) = self.owners[position]
                    && self.last_use[register.index()].is_some_and(|last| last > index)
                {
                    self.evict(position, allocation)?;
                }
            }

            for offset in 0..range.len() {
                let operand = self.operands[range.start + offset];
                let register = operand.register();

                if operand.is_use() && self.last_use[register.index()] == Some(index) {
                    self.release(register, function.registers[register.index()]);
                }
            }

            for offset in 0..range.len() {
                if let Operand::FixedDefinition { register, physical } =
                    self.operands[range.start + offset]
                {
                    let position = self
                        .available
                        .iter()
                        .position(|&candidate| candidate == physical)
                        .unwrap();

                    self.define(register, position, offset, allocation)?;
                }
            }

            for offset in 0..range.len() {
                if let Operand::Reuse { register, input } = self.operands[range.start + offset] {
                    let source = self.operands[range.start + input];
                    let assigned = self.assignments[input].unwrap();

                    let position = if self.outputs[assigned] {
                        if source.fixed_register().is_some() {
                            return Err(self.error("reuse conflicts with another fixed definition"));
                        }

                        let replacement = self.choose(
                            function.registers[register.index()],
                            true,
                            self.crossing[register.index()],
                        )?;

                        self.evict(replacement, allocation)?;

                        allocation.edits.push(Edit::Move {
                            from: self.available[assigned],
                            to: self.available[replacement],
                        });

                        self.assignments[input] = Some(replacement);
                        self.inputs[replacement] = Some(source.register());

                        replacement
                    } else {
                        assigned
                    };

                    self.define(register, position, offset, allocation)?;
                }
            }

            for offset in 0..range.len() {
                if let Operand::Definition(register) = self.operands[range.start + offset] {
                    let position = self.choose(
                        function.registers[register.index()],
                        false,
                        self.crossing[register.index()],
                    )?;

                    self.define(register, position, offset, allocation)?;
                }
            }

            let register_start = allocation.registers.len();

            for position in &self.assignments {
                allocation.registers.push(self.available[position.unwrap()]);
            }

            allocation.instructions.push(InstructionAllocation {
                registers: register_start..allocation.registers.len(),
                edits: edit_start..allocation.edits.len(),
            });

            for offset in 0..range.len() {
                let operand = self.operands[range.start + offset];
                let register = operand.register();

                if !operand.is_use() && self.last_use[register.index()].is_none() {
                    self.release(register, function.registers[register.index()]);
                }
            }
        }

        Ok(())
    }
}
