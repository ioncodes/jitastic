use wasm_encoder::{
    CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection, ImportSection,
    MemoryType, Module, RefType, TableType, TypeSection, ValType,
};

pub(crate) const BLOCK_SIGNATURE: u32 = 0;
pub(crate) const BLOCK_PARAMETERS: [ValType; 2] = [ValType::I32, ValType::I64];
pub(crate) const BLOCK_RESULTS: [ValType; 1] = [ValType::I64];
pub(crate) const IMPORT_MODULE: &str = "env";
pub(crate) const MEMORY_IMPORT: &str = "memory";
pub(crate) const TABLE_IMPORT: &str = "table";
pub(crate) const EXPORT: &str = "block";
pub(crate) const TABLE: u32 = 0;
pub(crate) const MEMORY: u32 = 0;

#[derive(Debug)]
pub(crate) struct Signatures {
    list: Vec<(Vec<ValType>, Vec<ValType>)>,
}

impl Default for Signatures {
    fn default() -> Self {
        Self {
            list: vec![(BLOCK_PARAMETERS.to_vec(), BLOCK_RESULTS.to_vec())],
        }
    }
}

impl Signatures {
    pub fn clear(&mut self) {
        self.list.truncate(1);
    }

    pub fn index(&mut self, parameters: &[ValType], results: &[ValType]) -> u32 {
        let position = self
            .list
            .iter()
            .position(|(known, returned)| known == parameters && returned == results);

        let index = position.unwrap_or_else(|| {
            self.list.push((parameters.to_vec(), results.to_vec()));
            self.list.len() - 1
        });

        index as u32
    }
}

pub(crate) fn assemble(signatures: &Signatures, function: &Function) -> Vec<u8> {
    let mut types = TypeSection::new();

    for (parameters, results) in &signatures.list {
        types
            .ty()
            .function(parameters.iter().copied(), results.iter().copied());
    }

    let mut imports = ImportSection::new();
    let memory = MemoryType {
        minimum: 0,
        maximum: None,
        memory64: false,
        shared: false,
        page_size_log2: None,
    };
    let table = TableType {
        element_type: RefType::FUNCREF,
        table64: false,
        minimum: 0,
        maximum: None,
        shared: false,
    };

    imports.import(IMPORT_MODULE, MEMORY_IMPORT, EntityType::Memory(memory));
    imports.import(IMPORT_MODULE, TABLE_IMPORT, EntityType::Table(table));

    let mut declarations = FunctionSection::new();
    declarations.function(BLOCK_SIGNATURE);

    let mut exports = ExportSection::new();
    exports.export(EXPORT, ExportKind::Func, 0);

    let mut code = CodeSection::new();
    code.function(function);

    let mut module = Module::new();
    module.section(&types);
    module.section(&imports);
    module.section(&declarations);
    module.section(&exports);
    module.section(&code);

    module.finish()
}
