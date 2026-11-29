use js_sys::{Function, Object, Reflect, Uint8Array, WebAssembly};
use wasm_bindgen::{JsCast, JsValue};
use wasm_encoder::Function as WasmFunction;

use crate::module::{self, EXPORT, IMPORT_MODULE, MEMORY_IMPORT, Signatures, TABLE_IMPORT};

const SLOT_CHUNK: u32 = 256;
const KEY_PARAMETER: u32 = 1;

pub(crate) struct Runtime {
    table: WebAssembly::Table,
    imports: Object,
    miss: Function,
    free: Vec<u32>,
}

fn describe(error: JsValue) -> String {
    match error.dyn_into::<js_sys::Error>() {
        Ok(error) => error.message().into(),
        Err(value) => format!("{value:?}"),
    }
}

fn instantiate(imports: &Object, bytes: &[u8]) -> Result<Function, String> {
    let buffer = Uint8Array::from(bytes);
    let module = WebAssembly::Module::new(&buffer).map_err(describe)?;
    let instance = WebAssembly::Instance::new(&module, imports).map_err(describe)?;
    let export = Reflect::get(&instance.exports(), &EXPORT.into()).map_err(describe)?;

    export
        .dyn_into::<Function>()
        .map_err(|_| "module export is not a function".to_owned())
}

impl Runtime {
    pub fn new() -> Result<Self, String> {
        let table = wasm_bindgen::function_table().unchecked_into::<WebAssembly::Table>();
        let environment = Object::new();
        let imports = Object::new();

        Reflect::set(&environment, &MEMORY_IMPORT.into(), &wasm_bindgen::memory())
            .map_err(describe)?;
        Reflect::set(&environment, &TABLE_IMPORT.into(), &table).map_err(describe)?;
        Reflect::set(&imports, &IMPORT_MODULE.into(), &environment).map_err(describe)?;

        let mut miss = WasmFunction::new([]);
        miss.instructions().local_get(KEY_PARAMETER).end();

        let bytes = module::assemble(&Signatures::default(), &miss);
        let miss = instantiate(&imports, &bytes)?;

        Ok(Self {
            table,
            imports,
            miss,
            free: Vec::new(),
        })
    }

    pub fn instantiate(&self, bytes: &[u8]) -> Result<Function, String> {
        instantiate(&self.imports, bytes)
    }

    pub fn allocate(&mut self) -> Result<u32, String> {
        if let Some(slot) = self.free.pop() {
            return Ok(slot);
        }

        let start = self
            .table
            .grow_with_value(SLOT_CHUNK, self.miss.clone().into())
            .map_err(|error| {
                format!(
                    "cannot grow the function table ({}), link the module with --growable-table",
                    describe(error)
                )
            })?;

        self.free.extend((start + 1..start + SLOT_CHUNK).rev());

        Ok(start)
    }

    pub fn install(&self, slot: u32, function: &Function) -> Result<(), String> {
        self.table.set(slot, function).map_err(describe)
    }

    pub fn reset(&self, slot: u32) -> Result<(), String> {
        self.install(slot, &self.miss)
    }

    pub fn release(&mut self, slot: u32) {
        if self.reset(slot).is_ok() {
            self.free.push(slot);
        }
    }
}
