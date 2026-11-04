use crate::{FunctionBuilder, GuestLayout, HostFunctions};

pub trait GuestMem {
    fn read(&self, address: u64, buffer: &mut [u8]) -> bool;
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryRegion<'a> {
    pub base: u64,
    pub bytes: &'a [u8],
}

impl GuestMem for MemoryRegion<'_> {
    fn read(&self, address: u64, buffer: &mut [u8]) -> bool {
        if !buffer.is_empty() && address.checked_add(buffer.len() as u64 - 1).is_none() {
            return false;
        }

        let Some(offset) = address.checked_sub(self.base) else {
            return false;
        };

        let Ok(offset) = usize::try_from(offset) else {
            return false;
        };

        let Some(end) = offset.checked_add(buffer.len()) else {
            return false;
        };

        let Some(bytes) = self.bytes.get(offset..end) else {
            return false;
        };

        buffer.copy_from_slice(bytes);
        true
    }
}

pub trait Frontend {
    type Decoded;

    fn layout(&self) -> &GuestLayout;

    fn host_functions(&self) -> &HostFunctions;

    fn decode(&self, memory: &dyn GuestMem, address: u64) -> Option<Self::Decoded>;

    fn size(&self, instruction: &Self::Decoded) -> u32;

    fn ends_block(&self, instruction: &Self::Decoded) -> bool;

    fn begin_block(&self, _builder: &mut FunctionBuilder, _entry_address: u64) {}

    fn translate(&self, builder: &mut FunctionBuilder, instruction: &Self::Decoded, address: u64);

    fn finish_block(&self, builder: &mut FunctionBuilder, next_address: u64);
}
