use std::io;

use crate::os;

const CODE_ALIGNMENT: usize = 16;

pub struct CodeArena {
    mapping: os::Mapping,
    capacity: usize,
    used: usize,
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
            let writable = self.mapping.writable.as_ptr();
            let executable = self.mapping.executable.as_ptr();

            os::begin_write(writable.add(first_page), pages)?;
            std::ptr::copy_nonoverlapping(code.as_ptr(), writable.add(start), code.len());
            os::finish_write(executable.add(first_page), pages)?;

            executable.add(start)
        };

        self.used = end;

        Ok(target)
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        unsafe { os::unmap(self.mapping, self.capacity) };
    }
}
