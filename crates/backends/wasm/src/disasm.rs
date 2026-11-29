pub fn disassemble(code: &[u8]) -> String {
    wasmprinter::print_bytes(code).unwrap_or_else(|error| format!("invalid module: {error}"))
}

pub fn disassemble_at(code: &[u8], _address: u64) -> String {
    disassemble(code)
}
