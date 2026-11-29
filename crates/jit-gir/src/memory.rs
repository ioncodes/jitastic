#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Endian {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestMemory {
    pub endian: Endian,
    pub address_bits: u8,
}

impl GuestMemory {
    pub const fn address_mask(self) -> u64 {
        match self.address_bits {
            0 => 0,
            64.. => u64::MAX,
            bits => u64::MAX >> (64 - bits),
        }
    }
}
