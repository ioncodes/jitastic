use std::fmt;

use crate::Type;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Slot(pub u16);

impl Slot {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Debug)]
pub struct SlotLayout {
    pub name: &'static str,
    pub offset: u32,
    pub ty: Type,
}

#[derive(Clone, Debug)]
pub struct GuestLayout {
    pub slots: Vec<SlotLayout>,
}

impl GuestLayout {
    pub fn slot(&self, slot: Slot) -> &SlotLayout {
        &self.slots[slot.index()]
    }
}

impl fmt::Display for GuestLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let last_index = self.slots.len().saturating_sub(1);
        let index_width = last_index.to_string().len();

        let mut name_width = 0;
        let mut type_width = 0;

        for slot in &self.slots {
            name_width = name_width.max(slot.name.chars().count());
            type_width = type_width.max(slot.ty.name().len());
        }

        writeln!(f, "guest_layout {{")?;

        for (index, slot) in self.slots.iter().enumerate() {
            let padding = name_width - slot.name.chars().count();

            writeln!(
                f,
                "  slot{index:<index_width$}  {}:{:padding$} {:<type_width$} @ 0x{:08x}",
                slot.name, "", slot.ty, slot.offset,
            )?;
        }

        writeln!(f, "}}")
    }
}

#[derive(Clone, Debug, Default)]
pub struct GuestLayoutBuilder {
    slots: Vec<SlotLayout>,
}

impl GuestLayoutBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_slot(&mut self, name: &'static str, ty: Type, offset: usize) -> Slot {
        assert!(
            self.slots.len() < SlotSet::CAPACITY,
            "too many slots for SlotSet"
        );
        assert_ne!(ty, Type::Void, "slot cannot have type void");

        let offset = u32::try_from(offset).expect("slot offset exceeds u32");
        let slot = Slot(self.slots.len() as u16);

        self.slots.push(SlotLayout { name, offset, ty });
        slot
    }

    pub fn build(self) -> GuestLayout {
        GuestLayout { slots: self.slots }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Default)]
pub struct SlotSet([u64; 4]);

impl SlotSet {
    pub const CAPACITY: usize = 4 * u64::BITS as usize;

    pub const fn empty() -> Self {
        SlotSet([0; 4])
    }

    pub const fn all() -> Self {
        SlotSet([u64::MAX; 4])
    }

    pub fn insert(&mut self, slot: Slot) {
        self.0[slot.index() / 64] |= 1 << (slot.index() % 64);
    }

    pub fn remove(&mut self, slot: Slot) {
        self.0[slot.index() / 64] &= !(1 << (slot.index() % 64));
    }

    pub fn contains(self, slot: Slot) -> bool {
        self.0[slot.index() / 64] & (1 << (slot.index() % 64)) != 0
    }

    pub fn clear(&mut self) {
        *self = Self::empty();
    }

    pub fn union(self, other: Self) -> Self {
        SlotSet(std::array::from_fn(|i| self.0[i] | other.0[i]))
    }

    pub fn difference(self, other: Self) -> Self {
        SlotSet(std::array::from_fn(|i| self.0[i] & !other.0[i]))
    }

    pub fn intersection(self, other: Self) -> Self {
        SlotSet(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    pub fn iter(self) -> impl Iterator<Item = Slot> {
        self.0.into_iter().enumerate().flat_map(|(word, mut bits)| {
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }

                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;

                Some(Slot((word * 64 + bit) as u16))
            })
        })
    }
}

impl fmt::Debug for SlotSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set()
            .entries(self.iter().map(|slot| slot.0))
            .finish()
    }
}

impl FromIterator<Slot> for SlotSet {
    fn from_iter<T: IntoIterator<Item = Slot>>(iter: T) -> Self {
        let mut set = SlotSet::empty();

        for slot in iter {
            set.insert(slot);
        }

        set
    }
}
