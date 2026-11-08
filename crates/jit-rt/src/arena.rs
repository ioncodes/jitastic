use std::cell::Cell;
use std::io;

use crate::os;

const CODE_ALIGNMENT: usize = 16;

pub struct CodeArena {
    mapping: os::Mapping,
    capacity: usize,
    used: Cell<usize>,
    page_size: usize,
}

impl CodeArena {
    pub fn new(capacity: usize) -> io::Result<Self> {
        let page_size = os::page_size();
        let capacity = capacity.max(1).next_multiple_of(page_size);
        let mapping = unsafe { os::map(capacity)? };

        Ok(Self {
            mapping,
            capacity,
            used: Cell::new(0),
            page_size,
        })
    }

    pub fn contains(&self, address: *const u8) -> bool {
        let start = self.mapping.executable.as_ptr() as usize;
        let address = address as usize;

        address >= start && address - start < self.used.get()
    }

    pub fn allocate(&self, code: &[u8]) -> io::Result<*const u8> {
        let start = self.used.get().next_multiple_of(CODE_ALIGNMENT);
        self.place(start, code)
    }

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

    unsafe fn write(&self, start: usize, bytes: &[u8]) -> io::Result<()> {
        let end = start + bytes.len();
        let first_page = start - start % self.page_size;
        let pages = end.next_multiple_of(self.page_size) - first_page;

        unsafe {
            let writable = self.mapping.writable.as_ptr();
            let executable = self.mapping.executable.as_ptr();

            os::begin_write(writable.add(first_page), pages)?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), writable.add(start), bytes.len());
            os::finish_write(executable.add(first_page), pages)
        }
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        unsafe { os::unmap(self.mapping, self.capacity) };
    }
}
