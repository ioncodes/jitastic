use std::fmt::Write;

use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};

pub fn disassemble(code: &[u8]) -> String {
    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut formatter = IntelFormatter::new();

    let options = formatter.options_mut();
    options.set_hex_prefix("0x");
    options.set_hex_suffix("");
    options.set_uppercase_hex(false);
    options.set_space_after_operand_separator(true);

    let mut output = String::new();
    let mut text = String::new();
    let mut bytes = String::new();

    while decoder.can_decode() {
        let instruction = decoder.decode();
        let offset = instruction.ip() as usize;

        text.clear();
        bytes.clear();

        formatter.format(&instruction, &mut text);

        for byte in &code[offset..offset + instruction.len()] {
            write!(bytes, "{byte:02x}").unwrap();
        }

        writeln!(output, "  {offset:08x}  {bytes:<30} {text}").unwrap();
    }

    output
}
