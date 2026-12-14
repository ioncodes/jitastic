use std::fmt;
use std::io;
use std::ops::Deref;

use jit_gir::{Effects, Endian, Function, Guest, Optimizations};
use jit_mir::{Allocation, MachineFunction, PhysicalRegister};
use jit_rt::{CodeArena, MemoryAccess, MemoryAccessCallbacks};

use crate::fault::{SiteFault, SitePatch};
use crate::link::{LinkEnvironment, LinkedCode, Registers};
use crate::lower::LowerState;
use crate::passes::FlagInstruction;
use crate::{AssemblyError, FaultError, LowerError, PinnedField, Trampoline};

/// The instruction set specific half of a JIT.
pub trait Backend: Sized + 'static {
    /// The machine instruction type that lowering produces.
    type Instruction: FlagInstruction + fmt::Display;

    /// The lowering pass from GIR to machine instructions.
    type Lowerer: Deref<Target = LowerState<Self::Instruction>>;

    /// Code that linked blocks append to leave the dispatcher.
    type LinkStubs;

    /// Bookkeeping for out of line fault stubs, if the backend has any.
    type FaultStubs: Default;

    /// The registers that may hold pinned guest slots, in assignment order.
    const PINNED_REGISTERS: &'static [PhysicalRegister];

    /// The allocatable registers of standalone blocks.
    const STANDALONE_REGISTERS: &'static [PhysicalRegister];

    /// The allocatable registers of linked blocks.
    const LINKED_REGISTERS: &'static [PhysicalRegister];

    /// Creates the lowering pass for blocks of `guest`.
    fn lowerer(
        guest: &Guest,
        access: MemoryAccess,
        memory_effects: Effects,
        optimizations: Optimizations,
        pinned: Vec<PinnedField>,
    ) -> Self::Lowerer;

    fn lower<'a>(
        lowerer: &'a mut Self::Lowerer,
        function: &Function,
        guest: &Guest,
    ) -> Result<&'a mut MachineFunction<Self::Instruction>, LowerError>;

    fn lowered(lowerer: &Self::Lowerer) -> &MachineFunction<Self::Instruction>;

    fn optimize(function: &mut MachineFunction<Self::Instruction>, optimizations: Optimizations);

    fn link_stubs() -> Result<Self::LinkStubs, AssemblyError>;

    /// Assembles a block, linked when an environment is given.
    fn assemble(
        function: &MachineFunction<Self::Instruction>,
        allocation: &Allocation,
        registers: &Registers<Self>,
        environment: Option<&mut LinkEnvironment<'_>>,
    ) -> Result<LinkedCode, AssemblyError>;

    /// Generates the trampoline that enters linked code, returning its code
    /// and the offset of the exit path.
    fn entry_trampoline(registers: &Registers<Self>) -> Result<(Vec<u8>, usize), AssemblyError>;

    /// Generates the slow path that a fastmem site calls once it faulted.
    fn memory_trampoline(
        trampoline: &Trampoline,
        endian: Endian,
        callbacks: &MemoryAccessCallbacks,
        fields: &[PinnedField],
    ) -> Result<Vec<u8>, AssemblyError>;

    /// Points the branch at `displacement` to `target`.
    ///
    /// # Safety
    ///
    /// `displacement` must locate a linkable branch that this backend emitted
    /// into `arena`.
    unsafe fn patch_link(
        arena: &CodeArena,
        displacement: *const u8,
        target: *const u8,
    ) -> io::Result<()>;

    /// Rewrites a fastmem site whose redirect budget is spent.
    fn patch_fault_site(
        stubs: &Self::FaultStubs,
        fault: SiteFault<'_>,
        arena: &CodeArena,
    ) -> Result<SitePatch, FaultError>;

    /// Handles a fault inside an out of line stub, if `address` lies in one.
    fn patch_stub(
        stubs: &Self::FaultStubs,
        address: *const u8,
        arena: &CodeArena,
    ) -> Option<Result<(), FaultError>> {
        let _ = (stubs, address, arena);
        None
    }

    fn forget_stub(stubs: &Self::FaultStubs, stub: usize) {
        let _ = (stubs, stub);
    }

    fn clear_stubs(stubs: &Self::FaultStubs) {
        let _ = stubs;
    }
}
