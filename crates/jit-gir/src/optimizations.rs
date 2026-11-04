#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Optimizations {
    pub known_pc: bool,
    pub reassociate: bool,
    pub fold_mask: bool,
    pub dead_code: bool,
    pub fuse_branch: bool,
}

impl Optimizations {
    pub const NONE: Self = Self {
        known_pc: false,
        reassociate: false,
        fold_mask: false,
        dead_code: false,
        fuse_branch: false,
    };

    pub const INLINE: Self = Self {
        known_pc: true,
        reassociate: true,
        fold_mask: true,
        dead_code: true,
        fuse_branch: true,
    };
}

impl Default for Optimizations {
    fn default() -> Self {
        Self::INLINE
    }
}
