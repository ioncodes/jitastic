use std::fmt;
use std::ops::Range;

use crate::{
    MachineFunction, MachineInstruction, Operand, PhysicalRegister, RegisterClass, RegisterSet,
    VirtualRegister,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpillSlot(pub u32);

impl SpillSlot {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for SpillSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spill{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    Register(PhysicalRegister),
    Spill(SpillSlot),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edit {
    Move {
        from: PhysicalRegister,
        to: PhysicalRegister,
    },
    Spill {
        from: PhysicalRegister,
        slot: SpillSlot,
    },
    Reload {
        slot: SpillSlot,
        to: PhysicalRegister,
    },
}

#[derive(Clone, Debug)]
struct InstructionAllocation {
    registers: Range<usize>,
    locations: Range<usize>,
    edits: Range<usize>,
    live: RegisterSet,
}

#[derive(Clone, Debug, Default)]
pub struct Allocation {
    instructions: Vec<InstructionAllocation>,
    registers: Vec<PhysicalRegister>,
    locations: Vec<Location>,
    edits: Vec<Edit>,
    spill_slots: Vec<RegisterClass>,
    used: RegisterSet,
}

impl Allocation {
    pub fn clear(&mut self) {
        self.used = RegisterSet::empty();
        self.instructions.clear();
        self.registers.clear();
        self.locations.clear();
        self.edits.clear();
        self.spill_slots.clear();
    }

    pub fn used_registers(&self) -> RegisterSet {
        self.used
    }

    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    pub fn registers(&self, instruction: usize) -> &[PhysicalRegister] {
        &self.registers[self.instructions[instruction].registers.clone()]
    }

    pub fn locations(&self, instruction: usize) -> &[Location] {
        &self.locations[self.instructions[instruction].locations.clone()]
    }

    pub fn edits(&self, instruction: usize) -> &[Edit] {
        &self.edits[self.instructions[instruction].edits.clone()]
    }

    /// Returns the registers that hold values live after the instruction.
    ///
    /// Only instructions that ask for it through
    /// [`MachineInstruction::needs_live_registers`] record this set, all
    /// others report an empty set.
    pub fn live_registers(&self, instruction: usize) -> RegisterSet {
        self.instructions[instruction].live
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

#[derive(Clone, Copy, Default)]
struct Liveness {
    definition: Option<usize>,
    last_use: Option<usize>,
    crossing: RegisterSet,
}

#[derive(Clone, Copy, Default)]
struct Placement {
    position: Option<usize>,
    spill: Option<SpillSlot>,
}

struct Physical {
    register: PhysicalRegister,
    owner: Option<VirtualRegister>,
    input: Option<VirtualRegister>,
}

#[derive(Default)]
pub struct LocalAllocator {
    operands: Vec<Operand>,
    ranges: Vec<Range<usize>>,
    liveness: Vec<Liveness>,
    clobbering: Vec<(usize, RegisterSet)>,
    physicals: Vec<Physical>,
    positions: [[u8; 32]; 2],
    classes: [u64; 2],
    occupied: u64,
    inputs: u64,
    outputs: u64,
    placements: Vec<Placement>,
    free_spills: [Vec<SpillSlot>; RegisterClass::ALL.len()],
    assignments: Vec<Option<usize>>,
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

        self.physicals.clear();
        self.occupied = 0;
        self.classes = [0; 2];

        for (position, &register) in available.iter().enumerate() {
            let class = register.class().index();
            self.classes[class] |= 1 << position;
            self.positions[class][register.number() as usize] = position as u8;
            self.physicals.push(Physical {
                register,
                owner: None,
                input: None,
            });
        }

        self.operands.clear();
        self.ranges.clear();
        self.liveness.clear();
        self.liveness
            .resize(function.registers.len(), Liveness::default());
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
                    if seen_definition || self.liveness[register.index()].definition.is_none() {
                        return Err(self.error(format!(
                            "{register} must be defined before use, and uses must precede definitions"
                        )));
                    }

                    let life = &mut self.liveness[register.index()];
                    let definition = life.definition.unwrap();
                    life.last_use = Some(index);

                    for &(at, mask) in &self.clobbering {
                        if at > definition {
                            life.crossing |= mask;
                        }
                    }
                } else {
                    seen_definition = true;

                    if self.liveness[register.index()].definition.is_some() {
                        return Err(self.error(format!("{register} has multiple definitions")));
                    }

                    if let Operand::Reuse { input, .. } = operand {
                        if !earlier.get(input).is_some_and(|input| {
                            input.is_use()
                                && !matches!(input, Operand::Anywhere(_))
                                && function.registers[input.register().index()] == class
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

                    self.liveness[register.index()].definition = Some(index);
                }
            }

            self.ranges.push(start..end);

            let clobbers = instruction.clobbers();

            if !clobbers.is_empty() {
                if let Some(entry) = self.clobbering.iter_mut().find(|entry| entry.1 == clobbers) {
                    entry.0 = index;
                } else {
                    self.clobbering.push((index, clobbers));
                }
            }
        }

        if !self.clobbering.is_empty() {
            for range in self.ranges.iter().rev() {
                for position in range.clone() {
                    if let Operand::Reuse { register, input } = self.operands[position] {
                        let source = self.operands[range.start + input].register();
                        let crossing = self.liveness[register.index()].crossing;

                        self.liveness[source.index()].crossing |= crossing;
                    }
                }
            }
        }

        self.placements.clear();
        self.placements
            .resize(function.registers.len(), Placement::default());

        for free in &mut self.free_spills {
            free.clear();
        }

        Ok(())
    }

    fn evict(
        &mut self,
        position: usize,
        allocation: &mut Allocation,
    ) -> Result<(), AllocationError> {
        let Some(register) = self.physicals[position].owner else {
            return Ok(());
        };

        if self.placements[register.index()].spill.is_none() {
            let physical = self.physicals[position].register;

            let slot = match self.free_spills[physical.class().index()].pop() {
                Some(slot) => slot,
                None => {
                    let index = u32::try_from(allocation.spill_slots.len())
                        .map_err(|_| self.error("too many spill slots"))?;

                    allocation.spill_slots.push(physical.class());

                    SpillSlot(index)
                }
            };

            allocation.edits.push(Edit::Spill {
                from: physical,
                slot,
            });

            self.placements[register.index()].spill = Some(slot);
        }

        self.occupied &= !(1 << position);
        self.physicals[position].owner = None;
        self.placements[register.index()].position = None;

        Ok(())
    }

    fn install(&mut self, register: VirtualRegister, position: usize) {
        if let Some(previous) = self.placements[register.index()].position {
            self.occupied &= !(1 << previous);
            self.physicals[previous].owner = None;
        }

        self.occupied |= 1 << position;
        self.physicals[position].owner = Some(register);
        self.placements[register.index()].position = Some(position);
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
        self.outputs |= 1 << position;
        self.assignments[offset] = Some(position);

        Ok(())
    }

    fn choose(
        &self,
        class: RegisterClass,
        protect_inputs: bool,
        avoid: RegisterSet,
    ) -> Result<usize, AllocationError> {
        let mut candidates = self.classes[class.index()] & !self.outputs;

        if protect_inputs {
            candidates &= !self.inputs;
        }

        let mut free = candidates & !self.occupied;

        if free != 0 {
            let first = free.trailing_zeros() as usize;

            while free != 0 {
                let position = free.trailing_zeros() as usize;

                if !avoid.contains(self.physicals[position].register) {
                    return Ok(position);
                }

                free &= free - 1;
            }

            return Ok(first);
        }

        let mut best = None;
        let mut best_key = (false, 0);

        while candidates != 0 {
            let position = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let physical = &self.physicals[position];
            let owner = physical.owner.unwrap();
            let last_use = self.liveness[owner.index()].last_use.unwrap_or(0);
            let key = (!avoid.contains(physical.register), last_use);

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
        if self.inputs & (1 << position) != 0
            && self.physicals[position]
                .input
                .is_some_and(|input| input != register)
        {
            return Err(self.error("fixed inputs require the same physical register"));
        }

        if self.physicals[position].owner != Some(register) {
            self.evict(position, allocation)?;

            let to = self.physicals[position].register;
            allocation.used.insert(to);

            match self.placements[register.index()].position {
                Some(source) => allocation.edits.push(Edit::Move {
                    from: self.physicals[source].register,
                    to,
                }),
                None => {
                    let slot = self.placements[register.index()].spill.ok_or_else(|| {
                        self.error(format!("{register} has no available definition"))
                    })?;

                    allocation.edits.push(Edit::Reload { slot, to });
                }
            }

            if !keep {
                self.install(register, position);
            }
        }

        self.inputs |= 1 << position;
        self.physicals[position].input = Some(register);

        Ok(())
    }

    fn release(&mut self, register: VirtualRegister, class: RegisterClass) {
        let placement = &mut self.placements[register.index()];

        if let Some(position) = placement.position.take() {
            self.occupied &= !(1 << position);
            self.physicals[position].owner = None;
        }

        if let Some(slot) = placement.spill.take() {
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

            self.inputs = 0;
            self.outputs = 0;

            let clobbers = instruction.clobbers();

            for offset in 0..range.len() {
                if let Operand::FixedUse { register, physical } =
                    self.operands[range.start + offset]
                {
                    let position = self.positions[physical.class().index()]
                        [physical.number() as usize] as usize;

                    let live_after = self.liveness[register.index()]
                        .last_use
                        .is_some_and(|last| last > index);
                    let preserved = self.placements[register.index()]
                        .position
                        .is_some_and(|source| !clobbers.contains(self.physicals[source].register));

                    self.place_input(register, position, live_after && preserved, allocation)?;
                    self.assignments[offset] = Some(position);
                }
            }

            for offset in 0..range.len() {
                if let Operand::Use(register) = self.operands[range.start + offset] {
                    let position = match self.placements[register.index()].position {
                        Some(position) => position,
                        None => self.choose(
                            function.registers[register.index()],
                            true,
                            self.liveness[register.index()].crossing,
                        )?,
                    };

                    self.place_input(register, position, false, allocation)?;
                    self.assignments[offset] = Some(position);
                }
            }

            if !clobbers.is_empty() {
                let mut active = self.occupied;

                while active != 0 {
                    let position = active.trailing_zeros() as usize;
                    active &= active - 1;

                    if clobbers.contains(self.physicals[position].register)
                        && let Some(register) = self.physicals[position].owner
                        && self.liveness[register.index()]
                            .last_use
                            .is_some_and(|last| last > index)
                    {
                        self.evict(position, allocation)?;
                    }
                }
            }

            let location_start = allocation.locations.len();

            for offset in 0..range.len() {
                let Operand::Anywhere(register) = self.operands[range.start + offset] else {
                    continue;
                };

                let placement = self.placements[register.index()];
                let location = match (placement.position, placement.spill) {
                    (Some(position), _) => Location::Register(self.physicals[position].register),
                    (None, Some(slot)) => Location::Spill(slot),
                    (None, None) => {
                        return Err(self.error(format!("{register} has no available definition")));
                    }
                };

                allocation.locations.push(location);
            }

            for offset in 0..range.len() {
                let operand = self.operands[range.start + offset];
                let register = operand.register();

                if operand.is_use()
                    && !matches!(operand, Operand::Anywhere(_))
                    && self.liveness[register.index()].last_use == Some(index)
                {
                    self.release(register, function.registers[register.index()]);
                }
            }

            for offset in 0..range.len() {
                if let Operand::FixedDefinition { register, physical } =
                    self.operands[range.start + offset]
                {
                    let position = self.positions[physical.class().index()]
                        [physical.number() as usize] as usize;

                    self.define(register, position, offset, allocation)?;
                }
            }

            for offset in 0..range.len() {
                if let Operand::Reuse { register, input } = self.operands[range.start + offset] {
                    let source = self.operands[range.start + input];
                    let assigned = self.assignments[input].unwrap();
                    let occupied = self.outputs & (1 << assigned) != 0;
                    let live = self.physicals[assigned].owner.is_some();

                    if occupied && source.fixed_register().is_some() {
                        return Err(self.error("reuse conflicts with another fixed definition"));
                    }

                    let position = if occupied || (live && source.fixed_register().is_none()) {
                        let replacement = self.choose(
                            function.registers[register.index()],
                            true,
                            self.liveness[register.index()].crossing,
                        )?;

                        self.evict(replacement, allocation)?;

                        allocation.edits.push(Edit::Move {
                            from: self.physicals[assigned].register,
                            to: self.physicals[replacement].register,
                        });

                        self.assignments[input] = Some(replacement);
                        self.inputs |= 1 << replacement;
                        self.physicals[replacement].input = Some(source.register());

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
                        self.liveness[register.index()].crossing,
                    )?;

                    self.define(register, position, offset, allocation)?;
                }
            }

            let register_start = allocation.registers.len();

            for (offset, position) in self.assignments.iter().enumerate() {
                if !matches!(self.operands[range.start + offset], Operand::Anywhere(_)) {
                    let register = self.physicals[position.unwrap()].register;
                    allocation.used.insert(register);
                    allocation.registers.push(register);
                }
            }

            let mut live = RegisterSet::empty();

            if instruction.needs_live_registers() {
                for physical in &self.physicals {
                    if let Some(register) = physical.owner
                        && self.liveness[register.index()]
                            .last_use
                            .is_some_and(|last| last > index)
                    {
                        live.insert(physical.register);
                    }
                }
            }

            allocation.instructions.push(InstructionAllocation {
                registers: register_start..allocation.registers.len(),
                locations: location_start..allocation.locations.len(),
                edits: edit_start..allocation.edits.len(),
                live,
            });

            for offset in 0..range.len() {
                let operand = self.operands[range.start + offset];
                let register = operand.register();
                let released = match operand {
                    Operand::Anywhere(_) => self.liveness[register.index()].last_use == Some(index),
                    _ => !operand.is_use() && self.liveness[register.index()].last_use.is_none(),
                };

                if released {
                    self.release(register, function.registers[register.index()]);
                }
            }
        }

        Ok(())
    }
}
