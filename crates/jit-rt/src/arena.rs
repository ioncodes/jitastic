use std::cell::{Cell, RefCell};
use std::io;
use std::ops::Range;

use crate::os;

const CODE_ALIGNMENT: usize = 16;

/// Written ranges at most this many bytes apart share one instruction cache
/// flush.
const FLUSH_GAP: usize = 256;

/// A fixed size region of executable memory that code is appended to.
pub struct CodeArena {
    mapping: os::Mapping,
    capacity: usize,
    used: Cell<usize>,
    page_size: usize,
    depth: Cell<usize>,
    written: RefCell<Vec<Range<usize>>>,
}

/// Closes a write batch, also when the batch unwinds.
struct Batch<'a> {
    arena: &'a CodeArena,
}

impl Batch<'_> {
    fn finish(self) -> io::Result<()> {
        let arena = self.arena;
        std::mem::forget(self);

        unsafe { arena.close() }
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        let _ = unsafe { self.arena.close() };
    }
}

impl CodeArena {
    /// Maps an arena of `capacity` bytes, rounded up to whole pages.
    pub fn new(capacity: usize) -> io::Result<Self> {
        let page_size = os::page_size();
        let capacity = capacity.max(1).next_multiple_of(page_size);
        let mapping = unsafe { os::map(capacity)? };

        Ok(Self {
            mapping,
            capacity,
            used: Cell::new(0),
            page_size,
            depth: Cell::new(0),
            written: RefCell::new(Vec::new()),
        })
    }

    pub fn contains(&self, address: *const u8) -> bool {
        let start = self.mapping.executable.as_ptr() as usize;
        let address = address as usize;

        address >= start && address - start < self.used.get()
    }

    /// Copies `code` into the arena and returns its address.
    ///
    /// Fails if `code` is empty or does not fit.
    pub fn allocate(&self, code: &[u8]) -> io::Result<*const u8> {
        let start = self.used.get().next_multiple_of(CODE_ALIGNMENT);
        self.place(start, code)
    }

    /// Like [`CodeArena::allocate`], but `code` receives the address the code will be placed at and
    /// returns the bytes.
    pub fn allocate_with<E: From<io::Error>>(
        &self,
        code: impl FnOnce(*const u8) -> Result<Vec<u8>, E>,
    ) -> Result<*const u8, E> {
        let start = self.used.get().next_multiple_of(CODE_ALIGNMENT);
        let address = unsafe { self.mapping.executable.as_ptr().add(start) };
        let code = code(address)?;

        Ok(self.place(start, &code)?)
    }

    fn place(&self, start: usize, code: &[u8]) -> io::Result<*const u8> {
        if code.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot allocate empty code",
            ));
        }

        if code.len() > self.capacity - start {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "code arena is full",
            ));
        }

        unsafe { self.write(start, code)? };
        self.used.set(start + code.len());

        Ok(unsafe { self.mapping.executable.as_ptr().add(start) })
    }

    /// Overwrites code at `address` with `bytes`.
    ///
    /// Fails if the range is not inside allocated code. Outside a [`CodeArena::batch`] the change
    /// is visible to execution when this returns.
    ///
    /// # Safety
    ///
    /// `bytes` must be valid code for that position, and no thread may be executing the overwritten
    /// bytes.
    pub unsafe fn patch(&self, address: *const u8, bytes: &[u8]) -> io::Result<()> {
        let start = (address as usize)
            .checked_sub(self.mapping.executable.as_ptr() as usize)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let end = start
            .checked_add(bytes.len())
            .ok_or(io::ErrorKind::InvalidInput)?;

        if end > self.used.get() {
            return Err(io::ErrorKind::InvalidInput.into());
        }

        if bytes.is_empty() {
            return Ok(());
        }

        unsafe { self.write(start, bytes) }
    }

    /// Runs `write` as one batch of arena writes.
    ///
    /// Every allocation and patch inside the batch shares one change of the
    /// memory protection and the instruction cache is flushed once when the
    /// outermost batch ends. Code written inside a batch must not run before
    /// the batch returns, so a patch that must take effect right away belongs
    /// outside of any batch. Batches nest, and an inner batch joins the outer
    /// one.
    pub fn batch<T>(&self, write: impl FnOnce() -> T) -> io::Result<T> {
        if self.depth.get() == 0 {
            unsafe { os::begin_writes() };
        }

        self.depth.set(self.depth.get() + 1);

        let batch = Batch { arena: self };
        let value = write();
        batch.finish()?;

        Ok(value)
    }

    unsafe fn close(&self) -> io::Result<()> {
        let depth = self.depth.get() - 1;
        self.depth.set(depth);

        if depth != 0 {
            return Ok(());
        }

        unsafe { os::end_writes() };

        let mut written = self.written.borrow_mut();

        if written.is_empty() {
            return Ok(());
        }

        written.sort_unstable_by_key(|range| range.start);

        let executable = self.mapping.executable.as_ptr();
        let mut result = Ok(());

        if os::PROTECTS_PAGES {
            for pages in coalesce(written.iter().map(|range| self.pages(range)), 0) {
                let protected = unsafe { os::protect(executable.add(pages.start), pages.len()) };
                result = result.and(protected);
            }
        }

        for range in coalesce(written.iter().cloned(), FLUSH_GAP) {
            let flushed = unsafe { os::flush(executable.add(range.start), range.len()) };
            result = result.and(flushed);
        }

        written.clear();

        result
    }

    fn pages(&self, range: &Range<usize>) -> Range<usize> {
        let start = range.start - range.start % self.page_size;

        start..range.end.next_multiple_of(self.page_size)
    }

    unsafe fn write(&self, start: usize, bytes: &[u8]) -> io::Result<()> {
        self.batch(|| unsafe { self.write_batched(start, bytes) })?
    }

    unsafe fn write_batched(&self, start: usize, bytes: &[u8]) -> io::Result<()> {
        let range = start..start + bytes.len();
        let mut written = self.written.borrow_mut();
        let writable = self.mapping.writable.as_ptr();

        if os::PROTECTS_PAGES {
            let pages = self.pages(&range);
            let unprotected = written.iter().any(|earlier| {
                let earlier = self.pages(earlier);
                earlier.start <= pages.start && pages.end <= earlier.end
            });

            if !unprotected {
                unsafe { os::unprotect(writable.add(pages.start), pages.len())? };
            }
        }

        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), writable.add(start), bytes.len()) };
        written.push(range);

        Ok(())
    }
}

/// Merges sorted ranges that overlap or lie at most `gap` bytes apart.
fn coalesce(
    ranges: impl Iterator<Item = Range<usize>>,
    gap: usize,
) -> impl Iterator<Item = Range<usize>> {
    let mut ranges = ranges.peekable();

    std::iter::from_fn(move || {
        let mut merged = ranges.next()?;

        while let Some(next) = ranges.next_if(|next| next.start <= merged.end + gap) {
            merged.end = merged.end.max(next.end);
        }

        Some(merged)
    })
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        unsafe { os::unmap(self.mapping, self.capacity) };
    }
}
