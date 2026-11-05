#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Optimizations {
    pub known_location: bool,
    pub reassociate: bool,
    pub fold_mask: bool,
    pub dead_code: bool,
    pub fuse_branch: bool,
    pub forward_stores: bool,
}

impl Optimizations {
    pub const NONE: Self = Self {
        known_location: false,
        reassociate: false,
        fold_mask: false,
        dead_code: false,
        fuse_branch: false,
        forward_stores: false,
    };

    pub const INLINE: Self = Self {
        known_location: true,
        reassociate: true,
        fold_mask: true,
        dead_code: true,
        fuse_branch: true,
        forward_stores: true,
    };
}

impl Default for Optimizations {
    fn default() -> Self {
        Self::INLINE
    }
}
