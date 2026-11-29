use std::fmt::{self, Write as _};

use crate::ir::write_joined;
use crate::{HostFunctionId, SlotSet, Type};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Effects {
    pub reads: SlotSet,
    pub writes: SlotSet,
    pub may_exit: bool,
}

impl Effects {
    pub const NONE: Effects = Effects {
        reads: SlotSet::empty(),
        writes: SlotSet::empty(),
        may_exit: false,
    };

    pub const ALL: Effects = Effects {
        reads: SlotSet::all(),
        writes: SlotSet::all(),
        may_exit: true,
    };
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostFunction {
    pub name: &'static str,
    pub address: usize,
    pub parameters: Vec<Type>,
    pub return_type: Type,
    pub effects: Effects,
}

pub trait HostType {
    const TYPE: Type;
}

macro_rules! impl_host_type {
    ($($rust:ty => $ty:expr),* $(,)?) => {
        $(impl HostType for $rust {
            const TYPE: Type = $ty;
        })*
    };
}

impl_host_type! {
    () => Type::Void,
    bool => Type::Bool,
    u8 => Type::I8,
    i8 => Type::I8,
    u16 => Type::I16,
    i16 => Type::I16,
    u32 => Type::I32,
    i32 => Type::I32,
    u64 => Type::I64,
    i64 => Type::I64,
    f32 => Type::F32,
    f64 => Type::F64,
}

pub unsafe trait HostFn: Copy {
    fn parameters() -> Vec<Type>;
    fn return_type() -> Type;
    fn address(self) -> usize;
}

macro_rules! impl_host_fn {
    ($($arg:ident),*) => {
        unsafe impl<S, R: HostType, $($arg: HostType),*> HostFn for extern "C" fn(&mut S, $($arg),*) -> R {
            fn parameters() -> Vec<Type> {
                vec![$($arg::TYPE),*]
            }

            fn return_type() -> Type {
                R::TYPE
            }

            fn address(self) -> usize {
                self as usize
            }
        }
    };
}

impl_host_fn!();
impl_host_fn!(A);
impl_host_fn!(A, B);
impl_host_fn!(A, B, C);
impl_host_fn!(A, B, C, D);
impl_host_fn!(A, B, C, D, E);

#[derive(Debug, Clone, Default)]
pub struct HostFunctions {
    functions: Vec<HostFunction>,
}

impl HostFunctions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<F: HostFn>(
        &mut self,
        name: &'static str,
        function: F,
        effects: Effects,
    ) -> HostFunctionId {
        unsafe {
            self.register_raw(HostFunction {
                name,
                address: function.address(),
                parameters: F::parameters(),
                return_type: F::return_type(),
                effects,
            })
        }
    }

    pub unsafe fn register_raw(&mut self, function: HostFunction) -> HostFunctionId {
        assert!(!function.name.is_empty(), "host function needs a name");
        assert!(
            self.functions
                .iter()
                .all(|other| other.name != function.name),
            "duplicate host function {}",
            function.name
        );
        assert_ne!(function.address, 0, "host function needs an address");
        assert!(
            !function.parameters.contains(&Type::Void),
            "host function parameter cannot be void"
        );

        let index = u32::try_from(self.functions.len()).expect("too many host functions");

        self.functions.push(function);

        HostFunctionId(index)
    }

    pub fn get(&self, id: HostFunctionId) -> Option<&HostFunction> {
        self.functions.get(id.0 as usize)
    }
}

impl fmt::Display for HostFunctions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut signatures = Vec::with_capacity(self.functions.len());
        let mut signature_width = 0;

        for function in &self.functions {
            let mut signature = format!("@{}(", function.name);

            write_joined(&mut signature, &function.parameters, ", ")?;
            write!(signature, ") -> {}", function.return_type)?;

            signature_width = signature_width.max(signature.len());
            signatures.push(signature);
        }

        writeln!(f, "host_functions {{")?;

        for (function, signature) in self.functions.iter().zip(&signatures) {
            let Effects {
                reads,
                writes,
                may_exit,
            } = function.effects;

            let mut effects = Vec::new();

            if !reads.is_empty() {
                effects.push("reads_state");
            }

            if !writes.is_empty() {
                effects.push("writes_state");
            }

            if may_exit {
                effects.push("may_exit");
            }

            let effects = if effects.is_empty() {
                "none".to_owned()
            } else {
                effects.join(", ")
            };

            writeln!(
                f,
                "  {signature:<signature_width$}  {effects}  @ 0x{:x}",
                function.address
            )?;
        }

        writeln!(f, "}}")
    }
}
