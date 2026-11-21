use std::fmt::Write;

use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::InstDecoder;

pub fn disassemble(code: &[u8]) -> String {
    disassemble_at(code, 0)
}

pub fn disassemble_at(code: &[u8], _address: u64) -> String {
    let decoder = InstDecoder::default();
    let mut output = String::new();

    for (index, chunk) in code.chunks(4).enumerate() {
        let offset = index * 4;
        let mut bytes = String::new();

        for byte in chunk {
            write!(bytes, "{byte:02x}").unwrap();
        }

        let text = if chunk.len() == 4 {
            let mut reader = U8Reader::new(chunk);

            match decoder.decode(&mut reader) {
                Ok(instruction) => instruction.to_string(),
                Err(_) => format!(
                    ".word 0x{:08x}",
                    u32::from_le_bytes(chunk.try_into().unwrap())
                ),
            }
        } else {
            String::from(".byte")
        };

        writeln!(output, "  {offset:08x}  {bytes:<10} {text}").unwrap();
    }

    output
}
