mod frontend;

use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::time::Instant;

use frontend::{BrainfuckFrontend, Context, TAPE_SIZE};
use jit_gir::{MemoryRegion, SlotSet};
use jit_rt::{DataMemory, Direct, Fastmem, MemoryAccess, MemoryAccessCallbacks};
use x64::{Config, FaultResult, Jit};

const HALF_TAPE_SIZE: usize = TAPE_SIZE as usize / 2;

struct Tape {
    low: *mut u8,
    high: [u8; HALF_TAPE_SIZE],
}

impl Tape {
    fn new() -> Self {
        let mapping = unsafe {
            libc::mmap(
                ptr::null_mut(),
                TAPE_SIZE as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };

        let tape = Self {
            low: mapping.cast(),
            high: [0; HALF_TAPE_SIZE],
        };
        unsafe {
            libc::mprotect(mapping, HALF_TAPE_SIZE, libc::PROT_READ | libc::PROT_WRITE)
        };

        tape
    }

    fn read(&self, address: usize) -> u8 {
        if address < HALF_TAPE_SIZE {
            unsafe { self.low.add(address).read() }
        } else {
            self.high[address - HALF_TAPE_SIZE]
        }
    }

    fn write(&mut self, address: usize, value: u8) {
        if address < HALF_TAPE_SIZE {
            unsafe { self.low.add(address).write(value) };
        } else {
            self.high[address - HALF_TAPE_SIZE] = value;
        }
    }
}

impl Drop for Tape {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.low.cast(), TAPE_SIZE as usize) };
    }
}

const DEFAULT_PROGRAM: &[u8] = b"
>++++++++[<+++++++++>-]<.>++++[<+++++++>-]<+.+++++++..+++.>>++++++[<+++++++>-]<+
+.------------.>++++++[<+++++++++>-]<+.<.+++.------.--------.>>>++++[<++++++++>-
]<+.
";

thread_local! {
    static SIGNAL_POINTER: AtomicPtr<()> = const { AtomicPtr::new(ptr::null_mut()) };
}

unsafe extern "C" fn handle_sigsegv(
    _signal: libc::c_int,
    info: *mut libc::siginfo_t,
    context: *mut libc::c_void,
) {
    let context = unsafe { &*context.cast::<libc::ucontext_t>() };
    let instruction_address = context.uc_mcontext.gregs[libc::REG_RIP as usize] as *const u8;
    let fault_address = unsafe { (*info).si_addr() }.cast::<u8>().cast_const();

    if let Ok(pointer) = SIGNAL_POINTER.try_with(|pointer| pointer.load(Ordering::Acquire)) {
        if let Some(jit) = unsafe { pointer.cast::<Jit<'_, BrainfuckFrontend>>().as_ref() } {
            match jit.handle_fault(instruction_address, fault_address) {
                Ok(FaultResult::Handled) => return,
                Ok(FaultResult::NotOurs) => {}
                Err(_) => std::process::abort(),
            }
        }
    }

    std::process::abort();
}

fn install_sigsegv_handler() {
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_flags = libc::SA_SIGINFO;
    action.sa_sigaction = handle_sigsegv as *const () as usize;
    unsafe { libc::sigemptyset(&mut action.sa_mask) };

    unsafe { libc::sigaction(libc::SIGSEGV, &action, ptr::null_mut()) };
}

unsafe extern "C" fn read_tape(tape: *mut u8, address: u64, _size: u32) -> u64 {
    let tape = unsafe { &mut *tape.cast::<Tape>() };
    u64::from(tape.read(address as usize))
}

unsafe extern "C" fn write_tape(
    tape: *mut u8,
    address: u64,
    _size: u32,
    value: u64,
) {
    let tape = unsafe { &mut *tape.cast::<Tape>() };
    tape.write(address as usize, value as u8);
}

fn main() {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();

    let mut program = match arguments.as_slice() {
        [] => DEFAULT_PROGRAM.to_vec(),
        [path] => std::fs::read(path).unwrap(),
        _ => panic!("usage: brainfuck [source.bf]"),
    };

    program.retain(|byte| b"><+-.,[]".contains(byte));

    let frontend = BrainfuckFrontend::new(&program).unwrap();
    let memory = MemoryRegion {
        base: 0,
        bytes: &program,
    };

    let config = Config {
        access: MemoryAccess::Fastmem,
        pinned: SlotSet::from_iter([frontend.pointer()]),
        ..Config::default()
    };
    let mut tape = Box::new(Tape::new());
    let mut jit = Jit::new(
        &frontend,
        config,
        DataMemory::Fastmem(Fastmem {
            direct: Direct {
                base: tape.low,
                size: TAPE_SIZE as usize,
            },
            callbacks: MemoryAccessCallbacks {
                user_context: ptr::from_mut(&mut *tape).cast(),
                read: read_tape,
                write: write_tape,
            },
        }),
    )
    .expect("cannot create the JIT");
    install_sigsegv_handler();
    let mut context = Context::default();
    let mut address = 0;
    let mut executed = 0;
    let started = Instant::now();

    while address < frontend.end() {
        let result = SIGNAL_POINTER.with(|pointer| {
            jit.run_linked(&memory, address, &mut context, 4096, pointer)
        }).unwrap_or_else(|error| panic!("{error}"));

        executed += result.blocks;

        match result.next {
            Some(next) => address = next,
            None => break,
        }
    }

    let elapsed = started.elapsed();

    eprintln!(
        "Compiled {} ops into {} blocks, executed {executed} blocks.",
        program.len(),
        jit.block_count()
    );
    eprintln!("Run time: {elapsed:?}");

    #[cfg(feature = "dump")]
    {
        let guest = jit_gir::Frontend::guest(&frontend);
        let mut addresses: Vec<u64> = jit.addresses().collect();
        addresses.sort_unstable();

        eprintln!("{}", guest.layout);
        eprintln!("{}", guest.host_functions);

        for address in addresses {
            let listing = jit
                .listing(&memory, address)
                .unwrap_or_else(|error| panic!("{error}"));

            eprintln!("{}", listing.gir);
            eprintln!("{}", listing.mir);
            eprintln!(
                "x64 func brainfuck_{address} {{\n{}}}\n",
                x64::disassemble_at(&listing.code, jit.code(address).unwrap().as_ptr() as u64)
            );
        }
    }

}
