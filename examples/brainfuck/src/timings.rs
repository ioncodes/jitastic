use std::fmt;
use std::ops::AddAssign;
use std::time::Duration;

#[derive(Clone, Copy, Default)]
pub struct Timings {
    pub gir: Duration,
    pub lower: Duration,
    pub allocate: Duration,
    pub assemble: Duration,
    pub place: Duration,
}

impl Timings {
    pub fn total(self) -> Duration {
        self.gir + self.lower + self.allocate + self.assemble + self.place
    }
}

impl AddAssign for Timings {
    fn add_assign(&mut self, other: Self) {
        self.gir += other.gir;
        self.lower += other.lower;
        self.allocate += other.allocate;
        self.assemble += other.assemble;
        self.place += other.place;
    }
}

impl fmt::Display for Timings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "gir {:?}, lower {:?}, allocate {:?}, assemble {:?}, place {:?}, total {:?}",
            self.gir,
            self.lower,
            self.allocate,
            self.assemble,
            self.place,
            self.total()
        )
    }
}
