#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Optimizations {
    pub fold_flags: bool,
    pub packed_bits: bool,
    pub common_subexpressions: bool,
    pub known_location: bool,
    pub reassociate: bool,
    pub fold_mask: bool,
    pub dead_code: bool,
    pub fuse_branch: bool,
    pub forward_stores: bool,
    /// Ignored. Conditional jumps always write dirty slots on the taken path
    /// only.
    #[deprecated(note = "conditional jump stores are always enabled, this field is ignored")]
    pub conditional_jump_stores: bool,
}

#[allow(deprecated)]
impl Optimizations {
    pub const NONE: Self = Self {
        fold_flags: false,
        packed_bits: false,
        common_subexpressions: false,
        known_location: false,
        reassociate: false,
        fold_mask: false,
        dead_code: false,
        fuse_branch: false,
        forward_stores: false,
        conditional_jump_stores: false,
    };

    pub const INLINE: Self = Self {
        fold_flags: true,
        packed_bits: true,
        common_subexpressions: true,
        known_location: true,
        reassociate: true,
        fold_mask: true,
        dead_code: true,
        fuse_branch: true,
        forward_stores: true,
        conditional_jump_stores: false,
    };
}

impl Default for Optimizations {
    fn default() -> Self {
        Self::INLINE
    }
}
