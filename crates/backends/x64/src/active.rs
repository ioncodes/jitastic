use std::cell::Cell;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use crate::{FaultError, FaultResult};

type Handler = fn(*const (), *const u8, *const u8) -> Result<FaultResult, FaultError>;

thread_local! {
    static ACTIVE: AtomicPtr<ActiveRun> = const { AtomicPtr::new(ptr::null_mut()) };
}

pub(crate) struct ActiveRun {
    context: *const (),
    handler: Handler,
    previous: Cell<*mut ActiveRun>,
    handling: AtomicBool,
}

impl ActiveRun {
    pub(crate) fn new(context: *const (), handler: Handler) -> Self {
        Self {
            context,
            handler,
            previous: Cell::new(ptr::null_mut()),
            handling: AtomicBool::new(false),
        }
    }

    pub(crate) fn enter(&self) -> ActiveGuard<'_> {
        ACTIVE.with(|active| {
            self.previous.set(active.load(Ordering::Acquire));
            active.store(ptr::from_ref(self).cast_mut(), Ordering::Release);
        });

        ActiveGuard { run: self }
    }
}

pub(crate) struct ActiveGuard<'a> {
    run: &'a ActiveRun,
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.store(self.run.previous.get(), Ordering::Release));
    }
}

struct HandlingGuard<'a>(&'a AtomicBool);

impl Drop for HandlingGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub fn handle_fault(
    instruction_address: *const u8,
    fault_address: *const u8,
) -> Result<FaultResult, FaultError> {
    let Ok(mut current) = ACTIVE.try_with(|active| active.load(Ordering::Acquire)) else {
        return Ok(FaultResult::NotOurs);
    };

    while let Some(run) = unsafe { current.as_ref() } {
        if run.handling.swap(true, Ordering::AcqRel) {
            return Ok(FaultResult::NotOurs);
        }

        let guard = HandlingGuard(&run.handling);
        let result = (run.handler)(run.context, instruction_address, fault_address);
        drop(guard);

        if result != Ok(FaultResult::NotOurs) {
            return result;
        }

        current = run.previous.get();
    }

    Ok(FaultResult::NotOurs)
}
