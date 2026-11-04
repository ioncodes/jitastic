use std::io;
use std::ptr::NonNull;

use crate::os;

const CODE_ALIGNMENT: usize = 16;

pub struct CodeArena {
    base: NonNull<u8>,
    capacity: usize,
    used: usize,
    page_size: usize,
}

impl CodeArena {
    pub fn new(capacity: usize) -> io::Result<Self> {
        let page_size = os::page_size();
        let capacity = capacity.max(1).next_multiple_of(page_size);
        let base = unsafe { os::map(capacity)? };

        Ok(Self {
            base,
            capacity,
            used: 0,
            page_size,
        })
    }

    pub fn allocate(&mut self, code: &[u8]) -> io::Result<*const u8> {
        if code.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot allocate empty code",
            ));
        }

        let start = self.used.next_multiple_of(CODE_ALIGNMENT);

        if code.len() > self.capacity - start {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "code arena is full",
            ));
        }

        let end = start + code.len();
        let first_page = start - start % self.page_size;
        let pages = end.next_multiple_of(self.page_size) - first_page;

        let target = unsafe {
            let page = self.base.as_ptr().add(first_page);
            let target = self.base.as_ptr().add(start);

            os::protect(page, pages, false)?;
            std::ptr::copy_nonoverlapping(code.as_ptr(), target, code.len());
            os::protect(page, pages, true)?;

            target
        };

        self.used = end;

        Ok(target)
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        unsafe { os::unmap(self.base, self.capacity) };
    }
}
