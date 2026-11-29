pub mod asm;
mod emit;
mod fault;
mod instruction;
mod link;
mod lower;
mod passes;
mod trampoline;

#[cfg(feature = "disasm")]
mod disasm;

use std::io;

use jit_backend::Backend;
use jit_backend::fault::{SiteFault, SitePatch};
use jit_backend::link::{LinkEnvironment, LinkedCode, Registers};
use jit_gir::{Effects, Endian, Function, Guest, Optimizations};
use jit_mir::{Allocation, MachineFunction, PhysicalRegister};
use jit_rt::{CodeArena, MemoryAccess, MemoryAccessCallbacks};

pub use emit::ALLOCATABLE_REGISTERS;
pub use instruction::Instruction;
pub use jit_backend::{
    AssemblyError, BinaryOperation, CarryOperation, Comparison, Compilation, Config, ContextSlot,
    EntryPoint, FaultError, FaultResult, FaultStatistics, FlagValue, Invalidation, JitError,
    Listing, LowerError, LowerErrorKind, PatchError, PatchKind, PatchSite, PinError, PinnedField,
    Predicate, Source, StateField, StateStore, StoreValue, Trampoline, TrampolineInstance,
    collect_trampolines,
};
pub use lower::Lowerer;

#[cfg(feature = "disasm")]
pub use disasm::*;

/// The AArch64 backend.
pub struct Arm64;

pub type Compiler<S> = jit_backend::Compiler<Arm64, S>;
pub type Block<S> = jit_backend::Block<Arm64, S>;
pub type Jit<'a, F> = jit_backend::Jit<'a, Arm64, F>;

impl Backend for Arm64 {
    type Instruction = Instruction;
    type Lowerer = Lowerer;
    type LinkStubs = ();
    type FaultStubs = ();

    const PINNED_REGISTERS: &'static [PhysicalRegister] = &link::PINNED_REGISTERS;
    const STANDALONE_REGISTERS: &'static [PhysicalRegister] = &ALLOCATABLE_REGISTERS;
    const LINKED_REGISTERS: &'static [PhysicalRegister] = &ALLOCATABLE_REGISTERS;

    fn lowerer(
        guest: &Guest,
        access: MemoryAccess,
        memory_effects: Effects,
        optimizations: Optimizations,
        pinned: Vec<PinnedField>,
    ) -> Lowerer {
        Lowerer::new(guest, access, memory_effects, optimizations, pinned)
    }

    fn lower<'a>(
        lowerer: &'a mut Lowerer,
        function: &Function,
        guest: &Guest,
    ) -> Result<&'a mut MachineFunction<Instruction>, LowerError> {
        lowerer.lower(function, guest)
    }

    fn lowered(lowerer: &Lowerer) -> &MachineFunction<Instruction> {
        lowerer.function()
    }

    fn optimize(function: &mut MachineFunction<Instruction>, optimizations: Optimizations) {
        passes::optimize(function, optimizations);
    }

    fn link_stubs() -> Result<(), AssemblyError> {
        Ok(())
    }

    fn assemble(
        function: &MachineFunction<Instruction>,
        allocation: &Allocation,
        registers: &Registers<Self>,
        environment: Option<&mut LinkEnvironment<'_>>,
    ) -> Result<LinkedCode, AssemblyError> {
        emit::assemble(function, allocation, registers, environment)
    }

    fn entry_trampoline(registers: &Registers<Self>) -> Result<(Vec<u8>, usize), AssemblyError> {
        link::trampoline(registers)
    }

    fn memory_trampoline(
        trampoline: &Trampoline,
        endian: Endian,
        callbacks: &MemoryAccessCallbacks,
        fields: &[PinnedField],
    ) -> Result<Vec<u8>, AssemblyError> {
        trampoline::generate(trampoline, endian, callbacks, fields)
    }

    unsafe fn patch_link(
        arena: &CodeArena,
        displacement: *const u8,
        target: *const u8,
    ) -> io::Result<()> {
        let word = asm::branch_word(false, displacement as usize, target as usize)
            .ok_or_else(|| io::Error::other("linked target is outside branch range"))?;

        unsafe { arena.patch(displacement, &word.to_le_bytes()) }
    }

    fn patch_fault_site(
        _stubs: &(),
        fault: SiteFault<'_>,
        arena: &CodeArena,
    ) -> Result<SitePatch, FaultError> {
        fault::patch_site(fault, arena)
    }
}
