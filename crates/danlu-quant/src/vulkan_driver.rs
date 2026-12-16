use crate::checkpoint::QuantError;
use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::collections::HashMap;
use std::ffi::CString;
use std::ptr;
use std::sync::{Arc, OnceLock};

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
pub const SPIRV_GENERATOR_DANLU: u32 = 0x444E_4C55;

pub const SPV_OP_NOP: u16 = 0;
pub const SPV_OP_NAME: u16 = 5;
pub const SPV_OP_EXTENSION: u16 = 10;
pub const SPV_OP_EXT_INST_IMPORT: u16 = 11;
pub const SPV_OP_EXT_INST: u16 = 12;
pub const SPV_OP_MEMORY_MODEL: u16 = 14;
pub const SPV_OP_ENTRY_POINT: u16 = 15;
pub const SPV_OP_EXECUTION_MODE: u16 = 16;
pub const SPV_OP_CAPABILITY: u16 = 17;
pub const SPV_OP_TYPE_VOID: u16 = 19;
pub const SPV_OP_TYPE_BOOL: u16 = 20;
pub const SPV_OP_TYPE_INT: u16 = 21;
pub const SPV_OP_TYPE_FLOAT: u16 = 22;
pub const SPV_OP_TYPE_VECTOR: u16 = 23;
pub const SPV_OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const SPV_OP_TYPE_STRUCT: u16 = 30;
pub const SPV_OP_TYPE_POINTER: u16 = 32;
pub const SPV_OP_TYPE_FUNCTION: u16 = 33;
pub const SPV_OP_CONSTANT: u16 = 43;
pub const SPV_OP_CONSTANT_NULL: u16 = 46;
pub const SPV_OP_FUNCTION: u16 = 54;
pub const SPV_OP_FUNCTION_END: u16 = 56;
pub const SPV_OP_VARIABLE: u16 = 59;
pub const SPV_OP_LOAD: u16 = 61;
pub const SPV_OP_STORE: u16 = 62;
pub const SPV_OP_ACCESS_CHAIN: u16 = 65;
pub const SPV_OP_DECORATE: u16 = 71;
pub const SPV_OP_MEMBER_DECORATE: u16 = 72;
pub const SPV_OP_COMPOSITE_EXTRACT: u16 = 81;
pub const SPV_OP_CONVERT_STOF: u16 = 111;
pub const SPV_OP_FCONVERT: u16 = 115;
pub const SPV_OP_UCONVERT: u16 = 113;
pub const SPV_OP_IADD: u16 = 128;
pub const SPV_OP_FADD: u16 = 129;
pub const SPV_OP_IMUL: u16 = 132;
pub const SPV_OP_FMUL: u16 = 133;
pub const SPV_OP_UDIV: u16 = 134;
pub const SPV_OP_ULESS_THAN: u16 = 176;
pub const SPV_OP_PHI: u16 = 245;
pub const SPV_OP_LOOP_MERGE: u16 = 246;
pub const SPV_OP_SELECTION_MERGE: u16 = 247;
pub const SPV_OP_LABEL: u16 = 248;
pub const SPV_OP_BRANCH: u16 = 249;
pub const SPV_OP_BRANCH_CONDITIONAL: u16 = 250;
pub const SPV_OP_RETURN: u16 = 253;
pub const SPV_OP_SDOT_KHR: u16 = 4450;
pub const SPV_OP_TYPE_COOP_MATRIX_KHR: u16 = 4456;
pub const SPV_OP_COOP_MATRIX_LOAD_KHR: u16 = 4457;
pub const SPV_OP_COOP_MATRIX_STORE_KHR: u16 = 4458;
pub const SPV_OP_COOP_MATRIX_MUL_ADD_KHR: u16 = 4459;

pub mod spv_cap {
    pub const SHADER: u32 = 1;
    pub const FLOAT16: u32 = 9;
    pub const INT8: u32 = 39;
    pub const STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
    pub const STORAGE_BUFFER_8BIT_ACCESS: u32 = 4448;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const DOT_PRODUCT_KHR: u32 = 6019;
    pub const DOT_PRODUCT_INPUT_4X8BIT_PACKED_KHR: u32 = 6021;
    pub const COOPERATIVE_MATRIX_KHR: u32 = 6022;
}

pub mod spv_addr {
    pub const LOGICAL: u32 = 0;
    pub const PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
}

pub mod spv_mem {
    pub const GLSL450: u32 = 1;
    pub const VULKAN: u32 = 3;
}

pub mod spv_storage {
    pub const INPUT: u32 = 1;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

pub mod spv_dec {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const NON_WRITABLE: u32 = 24;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(u32, u32),
    RuntimeArray(u32),
    Struct(u64),
    Pointer(u32, u32),
    Function(u32, u64),
    CoopMatrix(u32, u32, u32, u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ConstKey {
    Scalar32(u32, u32),
    Scalar64(u32, u64),
    Null(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvId(pub u32);

#[derive(Clone, Debug)]
pub struct SpirvBuilder {
    version: u32,
    next_id: u32,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    ext_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    debug_names: Vec<u32>,
    annotations: Vec<u32>,
    types_consts_globals: Vec<u32>,
    functions: Vec<u32>,
    type_cache: HashMap<TypeKey, u32>,
    const_cache: HashMap<ConstKey, u32>,
    struct_defs: Vec<(Vec<u32>, u32)>,
    fn_defs: Vec<(u32, Vec<u32>, u32)>,
}

impl Default for SpirvBuilder {
    fn default() -> Self {
        Self::new(SPIRV_VERSION_1_6)
    }
}

impl SpirvBuilder {
    pub fn new(version: u32) -> Self {
        Self {
            version,
            next_id: 1,
            capabilities: Vec::new(),
            extensions: Vec::new(),
            ext_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            debug_names: Vec::new(),
            annotations: Vec::new(),
            types_consts_globals: Vec::new(),
            functions: Vec::new(),
            type_cache: HashMap::new(),
            const_cache: HashMap::new(),
            struct_defs: Vec::new(),
            fn_defs: Vec::new(),
        }
    }

    #[inline]
    pub fn alloc_id(&mut self) -> SpirvId {
        let id = self.next_id;
        self.next_id += 1;
        SpirvId(id)
    }

    #[inline]
    pub fn bound(&self) -> u32 {
        self.next_id
    }

    fn encode_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        buf.push((wc << 16) | (opcode as u32));
        buf.extend_from_slice(operands);
    }

    fn push_str_words(words: &mut Vec<u32>, s: &str) {
        let bytes = s.as_bytes();
        let total_bytes = bytes.len() + 1;
        let word_count = total_bytes.div_ceil(4);
        for w_idx in 0..word_count {
            let mut chunk = [0u8; 4];
            for (b_off, dst) in chunk.iter_mut().enumerate() {
                let src_idx = w_idx * 4 + b_off;
                if src_idx < bytes.len() {
                    *dst = bytes[src_idx];
                }
            }
            words.push(u32::from_le_bytes(chunk));
        }
    }

    pub fn capability(&mut self, cap: u32) {
        Self::encode_inst(&mut self.capabilities, SPV_OP_CAPABILITY, &[cap]);
    }

    pub fn extension(&mut self, name: &str) {
        let mut ops = Vec::new();
        Self::push_str_words(&mut ops, name);
        Self::encode_inst(&mut self.extensions, SPV_OP_EXTENSION, &ops);
    }

    pub fn ext_inst_import(&mut self, name: &str) -> SpirvId {
        let id = self.alloc_id();
        let mut ops = vec![id.0];
        Self::push_str_words(&mut ops, name);
        Self::encode_inst(&mut self.ext_imports, SPV_OP_EXT_INST_IMPORT, &ops);
        id
    }

    pub fn memory_model(&mut self, addressing: u32, model: u32) {
        self.memory_model.clear();
        Self::encode_inst(&mut self.memory_model, SPV_OP_MEMORY_MODEL, &[addressing, model]);
    }

    pub fn entry_point(&mut self, exec_model: u32, func: SpirvId, name: &str, interfaces: &[SpirvId]) {
        let mut ops = vec![exec_model, func.0];
        Self::push_str_words(&mut ops, name);
        for &iface in interfaces {
            ops.push(iface.0);
        }
        Self::encode_inst(&mut self.entry_points, SPV_OP_ENTRY_POINT, &ops);
    }

    pub fn execution_mode_local_size(&mut self, func: SpirvId, x: u32, y: u32, z: u32) {
        Self::encode_inst(
            &mut self.execution_modes,
            SPV_OP_EXECUTION_MODE,
            &[func.0, 17, x, y, z],
        );
    }

    pub fn name(&mut self, target: SpirvId, label: &str) {
        let mut ops = vec![target.0];
        Self::push_str_words(&mut ops, label);
        Self::encode_inst(&mut self.debug_names, SPV_OP_NAME, &ops);
    }

    pub fn decorate(&mut self, target: SpirvId, decoration: u32, args: &[u32]) {
        let mut ops = vec![target.0, decoration];
        ops.extend_from_slice(args);
        Self::encode_inst(&mut self.annotations, SPV_OP_DECORATE, &ops);
    }

    pub fn member_decorate(&mut self, target: SpirvId, member: u32, decoration: u32, args: &[u32]) {
        let mut ops = vec![target.0, member, decoration];
        ops.extend_from_slice(args);
        Self::encode_inst(&mut self.annotations, SPV_OP_MEMBER_DECORATE, &ops);
    }

    pub fn type_void(&mut self) -> SpirvId {
        if let Some(&id) = self.type_cache.get(&TypeKey::Void) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(&mut self.types_consts_globals, SPV_OP_TYPE_VOID, &[id.0]);
        self.type_cache.insert(TypeKey::Void, id.0);
        id
    }

    pub fn type_bool(&mut self) -> SpirvId {
        if let Some(&id) = self.type_cache.get(&TypeKey::Bool) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(&mut self.types_consts_globals, SPV_OP_TYPE_BOOL, &[id.0]);
        self.type_cache.insert(TypeKey::Bool, id.0);
        id
    }

    pub fn type_int(&mut self, width: u32, signed: bool) -> SpirvId {
        let key = TypeKey::Int(width, signed);
        if let Some(&id) = self.type_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_TYPE_INT,
            &[id.0, width, signed as u32],
        );
        self.type_cache.insert(key, id.0);
        id
    }

    pub fn type_float(&mut self, width: u32) -> SpirvId {
        let key = TypeKey::Float(width);
        if let Some(&id) = self.type_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_TYPE_FLOAT,
            &[id.0, width],
        );
        self.type_cache.insert(key, id.0);
        id
    }

    pub fn type_vector(&mut self, comp: SpirvId, count: u32) -> SpirvId {
        let key = TypeKey::Vector(comp.0, count);
        if let Some(&id) = self.type_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_TYPE_VECTOR,
            &[id.0, comp.0, count],
        );
        self.type_cache.insert(key, id.0);
        id
    }

    pub fn type_runtime_array(&mut self, elem: SpirvId) -> SpirvId {
        let key = TypeKey::RuntimeArray(elem.0);
        if let Some(&id) = self.type_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_TYPE_RUNTIME_ARRAY,
            &[id.0, elem.0],
        );
        self.type_cache.insert(key, id.0);
        id
    }

    pub fn type_struct(&mut self, members: &[SpirvId], unique: bool) -> SpirvId {
        let raw: Vec<u32> = members.iter().map(|m| m.0).collect();
        if !unique
            && let Some((_, id)) = self.struct_defs.iter().find(|(m, _)| m == &raw)
        {
            return SpirvId(*id);
        }
        let id = self.alloc_id();
        let mut ops = vec![id.0];
        ops.extend_from_slice(&raw);
        Self::encode_inst(&mut self.types_consts_globals, SPV_OP_TYPE_STRUCT, &ops);
        if !unique {
            let sig = self.struct_defs.len() as u64;
            self.type_cache.insert(TypeKey::Struct(sig), id.0);
            self.struct_defs.push((raw, id.0));
        }
        id
    }

    pub fn type_pointer(&mut self, storage_class: u32, pointee: SpirvId) -> SpirvId {
        let key = TypeKey::Pointer(storage_class, pointee.0);
        if let Some(&id) = self.type_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_TYPE_POINTER,
            &[id.0, storage_class, pointee.0],
        );
        self.type_cache.insert(key, id.0);
        id
    }

    pub fn type_function(&mut self, ret: SpirvId, params: &[SpirvId]) -> SpirvId {
        let raw: Vec<u32> = params.iter().map(|p| p.0).collect();
        if let Some((_, _, id)) = self
            .fn_defs
            .iter()
            .find(|(r, p, _)| *r == ret.0 && p == &raw)
        {
            return SpirvId(*id);
        }
        let id = self.alloc_id();
        let mut ops = vec![id.0, ret.0];
        ops.extend_from_slice(&raw);
        Self::encode_inst(&mut self.types_consts_globals, SPV_OP_TYPE_FUNCTION, &ops);
        let sig = self.fn_defs.len() as u64;
        self.type_cache.insert(TypeKey::Function(ret.0, sig), id.0);
        self.fn_defs.push((ret.0, raw, id.0));
        id
    }

    pub fn type_cooperative_matrix_khr(
        &mut self,
        comp_ty: SpirvId,
        scope_const: SpirvId,
        rows_const: SpirvId,
        cols_const: SpirvId,
        use_const: SpirvId,
    ) -> SpirvId {
        let key = TypeKey::CoopMatrix(
            comp_ty.0,
            scope_const.0,
            rows_const.0,
            cols_const.0,
            use_const.0,
        );
        if let Some(&id) = self.type_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_TYPE_COOP_MATRIX_KHR,
            &[
                id.0,
                comp_ty.0,
                scope_const.0,
                rows_const.0,
                cols_const.0,
                use_const.0,
            ],
        );
        self.type_cache.insert(key, id.0);
        id
    }

    pub fn constant_u32(&mut self, ty: SpirvId, val: u32) -> SpirvId {
        let key = ConstKey::Scalar32(ty.0, val);
        if let Some(&id) = self.const_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_CONSTANT,
            &[ty.0, id.0, val],
        );
        self.const_cache.insert(key, id.0);
        id
    }

    pub fn constant_u64(&mut self, ty: SpirvId, val: u64) -> SpirvId {
        let key = ConstKey::Scalar64(ty.0, val);
        if let Some(&id) = self.const_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_CONSTANT,
            &[ty.0, id.0, lo, hi],
        );
        self.const_cache.insert(key, id.0);
        id
    }

    pub fn constant_null(&mut self, ty: SpirvId) -> SpirvId {
        let key = ConstKey::Null(ty.0);
        if let Some(&id) = self.const_cache.get(&key) {
            return SpirvId(id);
        }
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_CONSTANT_NULL,
            &[ty.0, id.0],
        );
        self.const_cache.insert(key, id.0);
        id
    }

    pub fn global_variable(&mut self, ptr_ty: SpirvId, storage_class: u32) -> SpirvId {
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.types_consts_globals,
            SPV_OP_VARIABLE,
            &[ptr_ty.0, id.0, storage_class],
        );
        id
    }

    pub fn fn_begin(&mut self, ret_ty: SpirvId, fn_ty: SpirvId) -> SpirvId {
        let id = self.alloc_id();
        Self::encode_inst(
            &mut self.functions,
            SPV_OP_FUNCTION,
            &[ret_ty.0, id.0, 0, fn_ty.0],
        );
        id
    }

    pub fn fn_label(&mut self, label_id: SpirvId) {
        Self::encode_inst(&mut self.functions, SPV_OP_LABEL, &[label_id.0]);
    }

    pub fn fn_inst(&mut self, opcode: u16, operands: &[u32]) {
        Self::encode_inst(&mut self.functions, opcode, operands);
    }

    pub fn fn_result_inst(&mut self, opcode: u16, result_ty: SpirvId, tail_ops: &[u32]) -> SpirvId {
        let res = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + tail_ops.len());
        ops.push(result_ty.0);
        ops.push(res.0);
        ops.extend_from_slice(tail_ops);
        Self::encode_inst(&mut self.functions, opcode, &ops);
        res
    }

    pub fn fn_return(&mut self) {
        Self::encode_inst(&mut self.functions, SPV_OP_RETURN, &[]);
    }

    pub fn fn_end(&mut self) {
        Self::encode_inst(&mut self.functions, SPV_OP_FUNCTION_END, &[]);
    }

    pub fn finish(self) -> Vec<u32> {
        let total_words = 5
            + self.capabilities.len()
            + self.extensions.len()
            + self.ext_imports.len()
            + self.memory_model.len()
            + self.entry_points.len()
            + self.execution_modes.len()
            + self.debug_names.len()
            + self.annotations.len()
            + self.types_consts_globals.len()
            + self.functions.len();
        let mut out = Vec::with_capacity(total_words);
        out.push(SPIRV_MAGIC);
        out.push(self.version);
        out.push(SPIRV_GENERATOR_DANLU);
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.capabilities);
        out.extend_from_slice(&self.extensions);
        out.extend_from_slice(&self.ext_imports);
        out.extend_from_slice(&self.memory_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.execution_modes);
        out.extend_from_slice(&self.debug_names);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.types_consts_globals);
        out.extend_from_slice(&self.functions);
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvModuleSummary {
    pub version: u32,
    pub bound: u32,
    pub instruction_count: usize,
    pub capabilities: Vec<u32>,
    pub entry_points: usize,
    pub function_count: usize,
}

pub fn validate_spirv_module(words: &[u32]) -> Result<SpirvModuleSummary, QuantError> {
    if words.len() < 5 {
        return Err(QuantError::InvalidShape(
            "SPIR-V module shorter than 5-word header".into(),
        ));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(QuantError::InvalidShape(format!(
            "invalid SPIR-V magic 0x{:08x}",
            words[0]
        )));
    }
    let version = words[1];
    let bound = words[3];
    if bound <= 1 {
        return Err(QuantError::InvalidShape(format!(
            "invalid SPIR-V SSA bound {bound}"
        )));
    }
    if words[4] != 0 {
        return Err(QuantError::InvalidShape(format!(
            "non-zero SPIR-V reserved schema word {}",
            words[4]
        )));
    }

    let mut pos = 5usize;
    let mut instruction_count = 0usize;
    let mut capabilities = Vec::new();
    let mut entry_points = 0usize;
    let mut function_count = 0usize;
    let mut seen_memory_model = false;
    let mut max_section = 0u8;
    let mut defined_ids = vec![false; bound as usize];
    let mut in_function = false;

    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(QuantError::InvalidShape(format!(
                "truncated SPIR-V instruction op={op} wc={wc} at word {pos}"
            )));
        }
        let ops = &words[pos + 1..pos + wc];
        let section = match op {
            SPV_OP_CAPABILITY => {
                if let Some(&c) = ops.first() {
                    capabilities.push(c);
                }
                0
            }
            SPV_OP_EXTENSION => 1,
            SPV_OP_EXT_INST_IMPORT => {
                check_def_id(&mut defined_ids, ops.first().copied(), bound)?;
                2
            }
            SPV_OP_MEMORY_MODEL => {
                seen_memory_model = true;
                3
            }
            SPV_OP_ENTRY_POINT => {
                entry_points += 1;
                4
            }
            SPV_OP_EXECUTION_MODE => 5,
            SPV_OP_NAME => 6,
            SPV_OP_DECORATE | SPV_OP_MEMBER_DECORATE => 7,
            SPV_OP_TYPE_VOID..=SPV_OP_TYPE_FUNCTION | SPV_OP_TYPE_COOP_MATRIX_KHR => {
                check_def_id(&mut defined_ids, ops.first().copied(), bound)?;
                8
            }
            SPV_OP_CONSTANT | SPV_OP_CONSTANT_NULL | SPV_OP_VARIABLE => {
                check_def_id(&mut defined_ids, ops.get(1).copied(), bound)?;
                if in_function { 9 } else { 8 }
            }
            SPV_OP_FUNCTION => {
                if in_function {
                    return Err(QuantError::InvalidShape(
                        "nested OpFunction in SPIR-V module".into(),
                    ));
                }
                check_def_id(&mut defined_ids, ops.get(1).copied(), bound)?;
                in_function = true;
                function_count += 1;
                9
            }
            SPV_OP_FUNCTION_END => {
                if !in_function {
                    return Err(QuantError::InvalidShape(
                        "OpFunctionEnd outside function".into(),
                    ));
                }
                in_function = false;
                9
            }
            SPV_OP_LABEL => {
                check_def_id(&mut defined_ids, ops.first().copied(), bound)?;
                9
            }
            SPV_OP_EXT_INST
            | SPV_OP_LOAD
            | SPV_OP_ACCESS_CHAIN
            | SPV_OP_COMPOSITE_EXTRACT
            | SPV_OP_CONVERT_STOF
            | SPV_OP_FCONVERT
            | SPV_OP_UCONVERT
            | SPV_OP_IADD
            | SPV_OP_FADD
            | SPV_OP_IMUL
            | SPV_OP_FMUL
            | SPV_OP_UDIV
            | SPV_OP_ULESS_THAN
            | SPV_OP_PHI
            | SPV_OP_SDOT_KHR
            | SPV_OP_COOP_MATRIX_LOAD_KHR
            | SPV_OP_COOP_MATRIX_MUL_ADD_KHR => {
                check_def_id(&mut defined_ids, ops.get(1).copied(), bound)?;
                9
            }
            _ => 9,
        };
        if section < max_section {
            return Err(QuantError::InvalidShape(format!(
                "SPIR-V section ordering violation at op={op} (section {section} < {max_section})"
            )));
        }
        max_section = section;
        instruction_count += 1;
        pos += wc;
    }

    if in_function {
        return Err(QuantError::InvalidShape(
            "unclosed OpFunction missing OpFunctionEnd".into(),
        ));
    }
    if !seen_memory_model || entry_points == 0 || function_count == 0 {
        return Err(QuantError::InvalidShape(
            "SPIR-V module missing memory model, entry point, or function".into(),
        ));
    }
    Ok(SpirvModuleSummary {
        version,
        bound,
        instruction_count,
        capabilities,
        entry_points,
        function_count,
    })
}

fn check_def_id(defined: &mut [bool], id: Option<u32>, bound: u32) -> Result<(), QuantError> {
    let Some(raw) = id else {
        return Err(QuantError::InvalidShape(
            "SPIR-V instruction missing result ID".into(),
        ));
    };
    if raw == 0 || raw >= bound {
        return Err(QuantError::InvalidShape(format!(
            "SPIR-V result ID {raw} out of bounds (bound={bound})"
        )));
    }
    if defined[raw as usize] {
        return Err(QuantError::InvalidShape(format!(
            "duplicate SPIR-V SSA definition for %{raw}"
        )));
    }
    defined[raw as usize] = true;
    Ok(())
}

pub fn emit_vec_add_f32_spirv(local_size_x: u32) -> Vec<u32> {
    let mut b = SpirvBuilder::new(SPIRV_VERSION_1_6);
    b.capability(spv_cap::SHADER);
    let _glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv_addr::LOGICAL, spv_mem::GLSL450);

    let void_ty = b.type_void();
    let bool_ty = b.type_bool();
    let u32_ty = b.type_int(32, false);
    let f32_ty = b.type_float(32);
    let uvec3_ty = b.type_vector(u32_ty, 3);

    let rt_f32 = b.type_runtime_array(f32_ty);
    b.decorate(rt_f32, spv_dec::ARRAY_STRIDE, &[4]);

    let buf_a_ty = b.type_struct(&[rt_f32], true);
    b.decorate(buf_a_ty, spv_dec::BLOCK, &[]);
    b.member_decorate(buf_a_ty, 0, spv_dec::OFFSET, &[0]);
    b.member_decorate(buf_a_ty, 0, spv_dec::NON_WRITABLE, &[]);

    let buf_b_ty = b.type_struct(&[rt_f32], true);
    b.decorate(buf_b_ty, spv_dec::BLOCK, &[]);
    b.member_decorate(buf_b_ty, 0, spv_dec::OFFSET, &[0]);
    b.member_decorate(buf_b_ty, 0, spv_dec::NON_WRITABLE, &[]);

    let buf_out_ty = b.type_struct(&[rt_f32], true);
    b.decorate(buf_out_ty, spv_dec::BLOCK, &[]);
    b.member_decorate(buf_out_ty, 0, spv_dec::OFFSET, &[0]);

    let pc_ty = b.type_struct(&[u32_ty], true);
    b.decorate(pc_ty, spv_dec::BLOCK, &[]);
    b.member_decorate(pc_ty, 0, spv_dec::OFFSET, &[0]);

    let ptr_sb_a = b.type_pointer(spv_storage::STORAGE_BUFFER, buf_a_ty);
    let ptr_sb_b = b.type_pointer(spv_storage::STORAGE_BUFFER, buf_b_ty);
    let ptr_sb_out = b.type_pointer(spv_storage::STORAGE_BUFFER, buf_out_ty);
    let ptr_sb_f32 = b.type_pointer(spv_storage::STORAGE_BUFFER, f32_ty);
    let ptr_pc = b.type_pointer(spv_storage::PUSH_CONSTANT, pc_ty);
    let ptr_pc_u32 = b.type_pointer(spv_storage::PUSH_CONSTANT, u32_ty);
    let ptr_in_uvec3 = b.type_pointer(spv_storage::INPUT, uvec3_ty);

    let var_a = b.global_variable(ptr_sb_a, spv_storage::STORAGE_BUFFER);
    b.decorate(var_a, spv_dec::DESCRIPTOR_SET, &[0]);
    b.decorate(var_a, spv_dec::BINDING, &[0]);

    let var_b = b.global_variable(ptr_sb_b, spv_storage::STORAGE_BUFFER);
    b.decorate(var_b, spv_dec::DESCRIPTOR_SET, &[0]);
    b.decorate(var_b, spv_dec::BINDING, &[1]);

    let var_out = b.global_variable(ptr_sb_out, spv_storage::STORAGE_BUFFER);
    b.decorate(var_out, spv_dec::DESCRIPTOR_SET, &[0]);
    b.decorate(var_out, spv_dec::BINDING, &[2]);

    let var_pc = b.global_variable(ptr_pc, spv_storage::PUSH_CONSTANT);
    let var_gid = b.global_variable(ptr_in_uvec3, spv_storage::INPUT);
    b.decorate(var_gid, spv_dec::BUILT_IN, &[28]);

    let c_zero = b.constant_u32(u32_ty, 0);
    let fn_ty = b.type_function(void_ty, &[]);
    let entry = b.fn_begin(void_ty, fn_ty);
    b.name(entry, "vec_add_f32");
    b.entry_point(5, entry, "vec_add_f32", &[var_gid, var_a, var_b, var_out, var_pc]);
    b.execution_mode_local_size(entry, local_size_x.max(1), 1, 1);

    let lbl_entry = b.alloc_id();
    let lbl_body = b.alloc_id();
    let lbl_exit = b.alloc_id();

    b.fn_label(lbl_entry);
    let gid_vec = b.fn_result_inst(SPV_OP_LOAD, uvec3_ty, &[var_gid.0]);
    let idx = b.fn_result_inst(SPV_OP_COMPOSITE_EXTRACT, u32_ty, &[gid_vec.0, 0]);
    let n_ptr = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u32, &[var_pc.0, c_zero.0]);
    let n_val = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[n_ptr.0]);
    let in_bounds = b.fn_result_inst(SPV_OP_ULESS_THAN, bool_ty, &[idx.0, n_val.0]);
    b.fn_inst(SPV_OP_SELECTION_MERGE, &[lbl_exit.0, 0]);
    b.fn_inst(
        SPV_OP_BRANCH_CONDITIONAL,
        &[in_bounds.0, lbl_body.0, lbl_exit.0],
    );

    b.fn_label(lbl_body);
    let pa = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_sb_f32, &[var_a.0, c_zero.0, idx.0]);
    let pb = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_sb_f32, &[var_b.0, c_zero.0, idx.0]);
    let pout = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_sb_f32, &[var_out.0, c_zero.0, idx.0]);
    let va = b.fn_result_inst(SPV_OP_LOAD, f32_ty, &[pa.0]);
    let vb = b.fn_result_inst(SPV_OP_LOAD, f32_ty, &[pb.0]);
    let sum = b.fn_result_inst(SPV_OP_FADD, f32_ty, &[va.0, vb.0]);
    b.fn_inst(SPV_OP_STORE, &[pout.0, sum.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_exit.0]);

    b.fn_label(lbl_exit);
    b.fn_return();
    b.fn_end();
    b.finish()
}

pub fn emit_gemv_q8_0_dp4a_spirv(local_size_x: u32) -> Vec<u32> {
    let mut b = SpirvBuilder::new(SPIRV_VERSION_1_6);
    b.capability(spv_cap::SHADER);
    b.capability(spv_cap::INT8);
    b.capability(spv_cap::FLOAT16);
    b.capability(spv_cap::STORAGE_BUFFER_8BIT_ACCESS);
    b.capability(spv_cap::STORAGE_BUFFER_16BIT_ACCESS);
    b.capability(spv_cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.capability(spv_cap::DOT_PRODUCT_KHR);
    b.capability(spv_cap::DOT_PRODUCT_INPUT_4X8BIT_PACKED_KHR);

    b.extension("SPV_KHR_physical_storage_buffer");
    b.extension("SPV_KHR_integer_dot_product");
    b.extension("SPV_KHR_8bit_storage");
    b.extension("SPV_KHR_16bit_storage");
    let _glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv_addr::PHYSICAL_STORAGE_BUFFER_64, spv_mem::GLSL450);

    let void_ty = b.type_void();
    let bool_ty = b.type_bool();
    let u32_ty = b.type_int(32, false);
    let i32_ty = b.type_int(32, true);
    let u64_ty = b.type_int(64, false);
    let f16_ty = b.type_float(16);
    let f32_ty = b.type_float(32);
    let uvec3_ty = b.type_vector(u32_ty, 3);

    let ptr_psb_f16 = b.type_pointer(spv_storage::PHYSICAL_STORAGE_BUFFER, f16_ty);
    let ptr_psb_f32 = b.type_pointer(spv_storage::PHYSICAL_STORAGE_BUFFER, f32_ty);
    let ptr_psb_u32 = b.type_pointer(spv_storage::PHYSICAL_STORAGE_BUFFER, u32_ty);

    // PushConstants: { w_ptr: u64, x_ptr: u64, out_ptr: u64, n_rows: u32, n_cols: u32 }
    let pc_ty = b.type_struct(&[u64_ty, u64_ty, u64_ty, u32_ty, u32_ty], true);
    b.decorate(pc_ty, spv_dec::BLOCK, &[]);
    b.member_decorate(pc_ty, 0, spv_dec::OFFSET, &[0]);
    b.member_decorate(pc_ty, 1, spv_dec::OFFSET, &[8]);
    b.member_decorate(pc_ty, 2, spv_dec::OFFSET, &[16]);
    b.member_decorate(pc_ty, 3, spv_dec::OFFSET, &[24]);
    b.member_decorate(pc_ty, 4, spv_dec::OFFSET, &[28]);

    let ptr_pc = b.type_pointer(spv_storage::PUSH_CONSTANT, pc_ty);
    let ptr_pc_u64 = b.type_pointer(spv_storage::PUSH_CONSTANT, u64_ty);
    let ptr_pc_u32 = b.type_pointer(spv_storage::PUSH_CONSTANT, u32_ty);
    let ptr_in_uvec3 = b.type_pointer(spv_storage::INPUT, uvec3_ty);

    let var_pc = b.global_variable(ptr_pc, spv_storage::PUSH_CONSTANT);
    let var_gid = b.global_variable(ptr_in_uvec3, spv_storage::INPUT);
    b.decorate(var_gid, spv_dec::BUILT_IN, &[28]);

    let c0 = b.constant_u32(u32_ty, 0);
    let c1 = b.constant_u32(u32_ty, 1);
    let c2 = b.constant_u32(u32_ty, 2);
    let c3 = b.constant_u32(u32_ty, 3);
    let c4 = b.constant_u32(u32_ty, 4);
    let c8 = b.constant_u32(u32_ty, 8);
    let c32 = b.constant_u32(u32_ty, 32);
    let c_blk_bytes = b.constant_u64(u64_ty, 34);
    let c_scale_bytes = b.constant_u64(u64_ty, 2);
    let c_four = b.constant_u64(u64_ty, 4);
    let c_fzero = b.constant_null(f32_ty);

    let fn_ty = b.type_function(void_ty, &[]);
    let entry = b.fn_begin(void_ty, fn_ty);
    b.name(entry, "gemv_q8_0_dp4a");
    b.entry_point(5, entry, "gemv_q8_0_dp4a", &[var_gid, var_pc]);
    b.execution_mode_local_size(entry, local_size_x.max(1), 1, 1);

    let lbl_entry = b.alloc_id();
    let lbl_row_ok = b.alloc_id();
    let lbl_blk_hdr = b.alloc_id();
    let lbl_blk_body = b.alloc_id();
    let lbl_k_hdr = b.alloc_id();
    let lbl_k_body = b.alloc_id();
    let lbl_k_cont = b.alloc_id();
    let lbl_k_exit = b.alloc_id();
    let lbl_blk_cont = b.alloc_id();
    let lbl_blk_exit = b.alloc_id();
    let lbl_exit = b.alloc_id();

    b.fn_label(lbl_entry);
    let gid_vec = b.fn_result_inst(SPV_OP_LOAD, uvec3_ty, &[var_gid.0]);
    let row = b.fn_result_inst(SPV_OP_COMPOSITE_EXTRACT, u32_ty, &[gid_vec.0, 0]);
    let p_nrows = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u32, &[var_pc.0, c3.0]);
    let nrows = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[p_nrows.0]);
    let row_ok = b.fn_result_inst(SPV_OP_ULESS_THAN, bool_ty, &[row.0, nrows.0]);
    b.fn_inst(SPV_OP_SELECTION_MERGE, &[lbl_exit.0, 0]);
    b.fn_inst(
        SPV_OP_BRANCH_CONDITIONAL,
        &[row_ok.0, lbl_row_ok.0, lbl_exit.0],
    );

    b.fn_label(lbl_row_ok);
    let p_w = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u64, &[var_pc.0, c0.0]);
    let w_base = b.fn_result_inst(SPV_OP_LOAD, u64_ty, &[p_w.0]);
    let p_x = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u64, &[var_pc.0, c1.0]);
    let x_base = b.fn_result_inst(SPV_OP_LOAD, u64_ty, &[p_x.0]);
    let p_out = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u64, &[var_pc.0, c2.0]);
    let out_base = b.fn_result_inst(SPV_OP_LOAD, u64_ty, &[p_out.0]);
    let p_ncols = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u32, &[var_pc.0, c4.0]);
    let ncols = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[p_ncols.0]);
    let nblocks = b.fn_result_inst(SPV_OP_UDIV, u32_ty, &[ncols.0, c32.0]);
    let row_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[row.0]);
    let nblocks_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[nblocks.0]);
    let row_blks = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[row_u64.0, nblocks_u64.0]);
    let row_bytes = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[row_blks.0, c_blk_bytes.0]);
    let w_row = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[w_base.0, row_bytes.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_blk_hdr.0]);

    b.fn_label(lbl_blk_hdr);
    let blk = b.alloc_id();
    let acc_blk = b.alloc_id();
    let blk_next = b.alloc_id();
    let acc_blk_next = b.alloc_id();
    b.fn_inst(
        SPV_OP_PHI,
        &[u32_ty.0, blk.0, c0.0, lbl_row_ok.0, blk_next.0, lbl_blk_cont.0],
    );
    b.fn_inst(
        SPV_OP_PHI,
        &[
            f32_ty.0,
            acc_blk.0,
            c_fzero.0,
            lbl_row_ok.0,
            acc_blk_next.0,
            lbl_blk_cont.0,
        ],
    );
    let blk_cond = b.fn_result_inst(SPV_OP_ULESS_THAN, bool_ty, &[blk.0, nblocks.0]);
    b.fn_inst(SPV_OP_LOOP_MERGE, &[lbl_blk_exit.0, lbl_blk_cont.0, 0]);
    b.fn_inst(
        SPV_OP_BRANCH_CONDITIONAL,
        &[blk_cond.0, lbl_blk_body.0, lbl_blk_exit.0],
    );

    b.fn_label(lbl_blk_body);
    let blk_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[blk.0]);
    let blk_off = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[blk_u64.0, c_blk_bytes.0]);
    let blk_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[w_row.0, blk_off.0]);
    let ptr_w_scale = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_f16, &[blk_addr.0]);
    let w_scale_f16 = b.fn_result_inst(SPV_OP_LOAD, f16_ty, &[ptr_w_scale.0, 2, 2]);
    let w_scale = b.fn_result_inst(SPV_OP_FCONVERT, f32_ty, &[w_scale_f16.0]);
    let qs_base = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[blk_addr.0, c_scale_bytes.0]);
    let x_blk_off = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[blk_u64.0, c_blk_bytes.0]);
    let x_blk_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[x_base.0, x_blk_off.0]);
    let ptr_x_scale = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_f16, &[x_blk_addr.0]);
    let x_scale_f16 = b.fn_result_inst(SPV_OP_LOAD, f16_ty, &[ptr_x_scale.0, 2, 2]);
    let x_scale = b.fn_result_inst(SPV_OP_FCONVERT, f32_ty, &[x_scale_f16.0]);
    let x_qs_base = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[x_blk_addr.0, c_scale_bytes.0]);
    let pair_scale = b.fn_result_inst(SPV_OP_FMUL, f32_ty, &[w_scale.0, x_scale.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_k_hdr.0]);

    b.fn_label(lbl_k_hdr);
    let k = b.alloc_id();
    let dot_acc = b.alloc_id();
    let k_next = b.alloc_id();
    let dot_next = b.alloc_id();
    let i_zero = b.constant_null(i32_ty);
    b.fn_inst(
        SPV_OP_PHI,
        &[u32_ty.0, k.0, c0.0, lbl_blk_body.0, k_next.0, lbl_k_cont.0],
    );
    b.fn_inst(
        SPV_OP_PHI,
        &[
            i32_ty.0,
            dot_acc.0,
            i_zero.0,
            lbl_blk_body.0,
            dot_next.0,
            lbl_k_cont.0,
        ],
    );
    let k_cond = b.fn_result_inst(SPV_OP_ULESS_THAN, bool_ty, &[k.0, c8.0]);
    b.fn_inst(SPV_OP_LOOP_MERGE, &[lbl_k_exit.0, lbl_k_cont.0, 0]);
    b.fn_inst(
        SPV_OP_BRANCH_CONDITIONAL,
        &[k_cond.0, lbl_k_body.0, lbl_k_exit.0],
    );

    b.fn_label(lbl_k_body);
    let k_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[k.0]);
    let k_off = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[k_u64.0, c_four.0]);
    let w_q_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[qs_base.0, k_off.0]);
    let x_q_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[x_qs_base.0, k_off.0]);
    let ptr_wq = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_u32, &[w_q_addr.0]);
    let ptr_xq = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_u32, &[x_q_addr.0]);
    let w_packed = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[ptr_wq.0, 2, 2]);
    let x_packed = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[ptr_xq.0, 2, 2]);
    let sdot = b.fn_result_inst(SPV_OP_SDOT_KHR, i32_ty, &[w_packed.0, x_packed.0, 0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_k_cont.0]);

    b.fn_label(lbl_k_cont);
    b.fn_inst(SPV_OP_IADD, &[i32_ty.0, dot_next.0, dot_acc.0, sdot.0]);
    b.fn_inst(SPV_OP_IADD, &[u32_ty.0, k_next.0, k.0, c1.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_k_hdr.0]);

    b.fn_label(lbl_k_exit);
    let dot_f32 = b.fn_result_inst(SPV_OP_CONVERT_STOF, f32_ty, &[dot_acc.0]);
    let contrib = b.fn_result_inst(SPV_OP_FMUL, f32_ty, &[dot_f32.0, pair_scale.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_blk_cont.0]);

    b.fn_label(lbl_blk_cont);
    b.fn_inst(SPV_OP_FADD, &[f32_ty.0, acc_blk_next.0, acc_blk.0, contrib.0]);
    b.fn_inst(SPV_OP_IADD, &[u32_ty.0, blk_next.0, blk.0, c1.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_blk_hdr.0]);

    b.fn_label(lbl_blk_exit);
    let row_out_off = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[row_u64.0, c_four.0]);
    let row_out_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[out_base.0, row_out_off.0]);
    let ptr_out_row = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_f32, &[row_out_addr.0]);
    b.fn_inst(SPV_OP_STORE, &[ptr_out_row.0, acc_blk.0, 2, 4]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_exit.0]);

    b.fn_label(lbl_exit);
    b.fn_return();
    b.fn_end();
    b.finish()
}

pub fn emit_gemm_coopmat_f16_spirv(tile_m: u32, tile_n: u32, tile_k: u32) -> Vec<u32> {
    let mut b = SpirvBuilder::new(SPIRV_VERSION_1_6);
    b.capability(spv_cap::SHADER);
    b.capability(spv_cap::FLOAT16);
    b.capability(spv_cap::VULKAN_MEMORY_MODEL);
    b.capability(spv_cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.capability(spv_cap::COOPERATIVE_MATRIX_KHR);

    b.extension("SPV_KHR_physical_storage_buffer");
    b.extension("SPV_KHR_cooperative_matrix");
    b.extension("SPV_KHR_vulkan_memory_model");
    let _glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv_addr::PHYSICAL_STORAGE_BUFFER_64, spv_mem::VULKAN);

    let void_ty = b.type_void();
    let bool_ty = b.type_bool();
    let u32_ty = b.type_int(32, false);
    let u64_ty = b.type_int(64, false);
    let f16_ty = b.type_float(16);
    let f32_ty = b.type_float(32);
    let uvec3_ty = b.type_vector(u32_ty, 3);

    let c_scope_subgroup = b.constant_u32(u32_ty, 3);
    let c_tm = b.constant_u32(u32_ty, tile_m.max(8));
    let c_tn = b.constant_u32(u32_ty, tile_n.max(8));
    let c_tk = b.constant_u32(u32_ty, tile_k.max(8));
    let c_use_a = b.constant_u32(u32_ty, 0);
    let c_use_b = b.constant_u32(u32_ty, 1);
    let c_use_c = b.constant_u32(u32_ty, 2);

    let coop_a = b.type_cooperative_matrix_khr(f16_ty, c_scope_subgroup, c_tm, c_tk, c_use_a);
    let coop_b = b.type_cooperative_matrix_khr(f16_ty, c_scope_subgroup, c_tk, c_tn, c_use_b);
    let coop_c = b.type_cooperative_matrix_khr(f32_ty, c_scope_subgroup, c_tm, c_tn, c_use_c);

    let ptr_psb_f16 = b.type_pointer(spv_storage::PHYSICAL_STORAGE_BUFFER, f16_ty);
    let ptr_psb_f32 = b.type_pointer(spv_storage::PHYSICAL_STORAGE_BUFFER, f32_ty);

    // PushConstants: { a_ptr: u64, b_ptr: u64, c_ptr: u64, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32 }
    let pc_ty = b.type_struct(
        &[
            u64_ty, u64_ty, u64_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty,
        ],
        true,
    );
    b.decorate(pc_ty, spv_dec::BLOCK, &[]);
    b.member_decorate(pc_ty, 0, spv_dec::OFFSET, &[0]);
    b.member_decorate(pc_ty, 1, spv_dec::OFFSET, &[8]);
    b.member_decorate(pc_ty, 2, spv_dec::OFFSET, &[16]);
    b.member_decorate(pc_ty, 3, spv_dec::OFFSET, &[24]);
    b.member_decorate(pc_ty, 4, spv_dec::OFFSET, &[28]);
    b.member_decorate(pc_ty, 5, spv_dec::OFFSET, &[32]);
    b.member_decorate(pc_ty, 6, spv_dec::OFFSET, &[36]);
    b.member_decorate(pc_ty, 7, spv_dec::OFFSET, &[40]);
    b.member_decorate(pc_ty, 8, spv_dec::OFFSET, &[44]);

    let ptr_pc = b.type_pointer(spv_storage::PUSH_CONSTANT, pc_ty);
    let ptr_pc_u64 = b.type_pointer(spv_storage::PUSH_CONSTANT, u64_ty);
    let ptr_pc_u32 = b.type_pointer(spv_storage::PUSH_CONSTANT, u32_ty);
    let ptr_in_uvec3 = b.type_pointer(spv_storage::INPUT, uvec3_ty);

    let var_pc = b.global_variable(ptr_pc, spv_storage::PUSH_CONSTANT);
    let var_wgid = b.global_variable(ptr_in_uvec3, spv_storage::INPUT);
    b.decorate(var_wgid, spv_dec::BUILT_IN, &[26]);

    let c0 = b.constant_u32(u32_ty, 0);
    let c1 = b.constant_u32(u32_ty, 1);
    let c2 = b.constant_u32(u32_ty, 2);
    let c5 = b.constant_u32(u32_ty, 5);
    let c6 = b.constant_u32(u32_ty, 6);
    let c7 = b.constant_u32(u32_ty, 7);
    let c8 = b.constant_u32(u32_ty, 8);
    let c_two = b.constant_u64(u64_ty, 2);
    let c_four = b.constant_u64(u64_ty, 4);
    let c_row_major = b.constant_u32(u32_ty, 0);
    let c_coop_zero = b.constant_null(coop_c);

    let fn_ty = b.type_function(void_ty, &[]);
    let entry = b.fn_begin(void_ty, fn_ty);
    b.name(entry, "gemm_coopmat_f16");
    b.entry_point(5, entry, "gemm_coopmat_f16", &[var_wgid, var_pc]);
    b.execution_mode_local_size(entry, 32, 1, 1);

    let lbl_entry = b.alloc_id();
    let lbl_k_hdr = b.alloc_id();
    let lbl_k_body = b.alloc_id();
    let lbl_k_cont = b.alloc_id();
    let lbl_k_exit = b.alloc_id();

    b.fn_label(lbl_entry);
    let wgid = b.fn_result_inst(SPV_OP_LOAD, uvec3_ty, &[var_wgid.0]);
    let tile_row_idx = b.fn_result_inst(SPV_OP_COMPOSITE_EXTRACT, u32_ty, &[wgid.0, 1]);
    let tile_col_idx = b.fn_result_inst(SPV_OP_COMPOSITE_EXTRACT, u32_ty, &[wgid.0, 0]);
    let row0 = b.fn_result_inst(SPV_OP_IMUL, u32_ty, &[tile_row_idx.0, c_tm.0]);
    let col0 = b.fn_result_inst(SPV_OP_IMUL, u32_ty, &[tile_col_idx.0, c_tn.0]);

    let p_a = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u64, &[var_pc.0, c0.0]);
    let a_base = b.fn_result_inst(SPV_OP_LOAD, u64_ty, &[p_a.0]);
    let p_b = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u64, &[var_pc.0, c1.0]);
    let b_base = b.fn_result_inst(SPV_OP_LOAD, u64_ty, &[p_b.0]);
    let p_c = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u64, &[var_pc.0, c2.0]);
    let c_base = b.fn_result_inst(SPV_OP_LOAD, u64_ty, &[p_c.0]);

    let p_k = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u32, &[var_pc.0, c5.0]);
    let k_dim = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[p_k.0]);
    let p_lda = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u32, &[var_pc.0, c6.0]);
    let lda = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[p_lda.0]);
    let p_ldb = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u32, &[var_pc.0, c7.0]);
    let ldb = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[p_ldb.0]);
    let p_ldc = b.fn_result_inst(SPV_OP_ACCESS_CHAIN, ptr_pc_u32, &[var_pc.0, c8.0]);
    let ldc = b.fn_result_inst(SPV_OP_LOAD, u32_ty, &[p_ldc.0]);

    let row0_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[row0.0]);
    let col0_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[col0.0]);
    let lda_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[lda.0]);
    let ldb_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[ldb.0]);
    let ldc_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[ldc.0]);
    let a_row_elems = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[row0_u64.0, lda_u64.0]);
    let a_row_bytes = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[a_row_elems.0, c_two.0]);
    let a_row_ptr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[a_base.0, a_row_bytes.0]);
    let b_col_bytes = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[col0_u64.0, c_two.0]);
    let b_col_ptr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[b_base.0, b_col_bytes.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_k_hdr.0]);

    b.fn_label(lbl_k_hdr);
    let k_idx = b.alloc_id();
    let acc_mat = b.alloc_id();
    let k_next = b.alloc_id();
    let acc_next = b.alloc_id();
    b.fn_inst(
        SPV_OP_PHI,
        &[u32_ty.0, k_idx.0, c0.0, lbl_entry.0, k_next.0, lbl_k_cont.0],
    );
    b.fn_inst(
        SPV_OP_PHI,
        &[
            coop_c.0,
            acc_mat.0,
            c_coop_zero.0,
            lbl_entry.0,
            acc_next.0,
            lbl_k_cont.0,
        ],
    );
    let k_cond = b.fn_result_inst(SPV_OP_ULESS_THAN, bool_ty, &[k_idx.0, k_dim.0]);
    b.fn_inst(SPV_OP_LOOP_MERGE, &[lbl_k_exit.0, lbl_k_cont.0, 0]);
    b.fn_inst(
        SPV_OP_BRANCH_CONDITIONAL,
        &[k_cond.0, lbl_k_body.0, lbl_k_exit.0],
    );

    b.fn_label(lbl_k_body);
    let k_u64 = b.fn_result_inst(SPV_OP_UCONVERT, u64_ty, &[k_idx.0]);
    let a_off = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[k_u64.0, c_two.0]);
    let a_tile_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[a_row_ptr.0, a_off.0]);
    let a_tile_ptr = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_f16, &[a_tile_addr.0]);
    let b_row_elems = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[k_u64.0, ldb_u64.0]);
    let b_off = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[b_row_elems.0, c_two.0]);
    let b_tile_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[b_col_ptr.0, b_off.0]);
    let b_tile_ptr = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_f16, &[b_tile_addr.0]);

    let mat_a = b.fn_result_inst(
        SPV_OP_COOP_MATRIX_LOAD_KHR,
        coop_a,
        &[a_tile_ptr.0, c_row_major.0, lda.0, 2, 2],
    );
    let mat_b = b.fn_result_inst(
        SPV_OP_COOP_MATRIX_LOAD_KHR,
        coop_b,
        &[b_tile_ptr.0, c_row_major.0, ldb.0, 2, 2],
    );
    b.fn_inst(SPV_OP_BRANCH, &[lbl_k_cont.0]);

    b.fn_label(lbl_k_cont);
    b.fn_inst(
        SPV_OP_COOP_MATRIX_MUL_ADD_KHR,
        &[coop_c.0, acc_next.0, mat_a.0, mat_b.0, acc_mat.0],
    );
    b.fn_inst(SPV_OP_IADD, &[u32_ty.0, k_next.0, k_idx.0, c_tk.0]);
    b.fn_inst(SPV_OP_BRANCH, &[lbl_k_hdr.0]);

    b.fn_label(lbl_k_exit);
    let c_row_elems = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[row0_u64.0, ldc_u64.0]);
    let c_elems = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[c_row_elems.0, col0_u64.0]);
    let c_bytes = b.fn_result_inst(SPV_OP_IMUL, u64_ty, &[c_elems.0, c_four.0]);
    let c_tile_addr = b.fn_result_inst(SPV_OP_IADD, u64_ty, &[c_base.0, c_bytes.0]);
    let c_tile_ptr = b.fn_result_inst(SPV_OP_UCONVERT, ptr_psb_f32, &[c_tile_addr.0]);
    b.fn_inst(
        SPV_OP_COOP_MATRIX_STORE_KHR,
        &[c_tile_ptr.0, acc_mat.0, c_row_major.0, ldc.0, 2, 4],
    );
    b.fn_return();
    b.fn_end();
    b.finish()
}

// --- Pure-Rust Dynamic dlopen Vulkan Compute Driver ---

pub type VkResult = c_int;
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandPool = *mut c_void;
pub type VkCommandBuffer = *mut c_void;
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkShaderModule = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkPipelineLayout = u64;
pub type VkPipeline = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;
pub type VkFence = u64;

const VK_SUCCESS: VkResult = 0;
const VK_STRUCTURE_TYPE_APPLICATION_INFO: c_int = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: c_int = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: c_int = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: c_int = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: c_int = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: c_int = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: c_int = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: c_int = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: c_int = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: c_int = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: c_int = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: c_int = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: c_int = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: c_int = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: c_int = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: c_int = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: c_int = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: c_int = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: c_int = 42;

const VK_QUEUE_COMPUTE_BIT: c_uint = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: c_uint = 0x0000_0020;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: c_uint = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: c_uint = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: c_uint = 0x0000_0004;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: c_int = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: c_uint = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: c_int = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: c_uint = 0x0000_0002;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: c_uint = 0x0000_0001;

#[repr(C)]
pub struct VkApplicationInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub struct VkInstanceCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_application_info: *const VkApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
pub struct VkDeviceQueueCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
pub struct VkDeviceCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
pub struct VkPhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: c_int,
    pub device_name: [c_char; 256],
    pub pipeline_cache_uuid: [u8; 16],
    pub limits_pad: [u8; 512],
    pub sparse_pad: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryType {
    pub property_flags: u32,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryHeap {
    pub size: u64,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
pub struct VkExtensionProperties {
    pub extension_name: [c_char; 256],
    pub spec_version: u32,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: c_int,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
pub struct VkMemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
    pub _pad: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
    pub _pad: u32,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub code_size: usize,
    pub p_code: *const u32,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: c_int,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub p_immutable_samplers: *const c_void,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct VkPushConstantRange {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub set_layout_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: VkShaderModule,
    pub p_name: *const c_char,
    pub p_specialization_info: *const c_void,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub base_pipeline_handle: VkPipeline,
    pub base_pipeline_index: i32,
    pub _pad: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolSize {
    pub ty: c_int,
    pub descriptor_count: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub descriptor_pool: VkDescriptorPool,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: u64,
    pub range: u64,
}

#[repr(C)]
pub struct VkWriteDescriptorSet {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub dst_set: VkDescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: c_int,
    pub p_image_info: *const c_void,
    pub p_buffer_info: *const VkDescriptorBufferInfo,
    pub p_texel_buffer_view: *const c_void,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub command_pool: VkCommandPool,
    pub level: c_int,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const u64,
    pub p_wait_dst_stage_mask: *const u32,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const VkCommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const u64,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub s_type: c_int,
    pub p_next: *const c_void,
    pub flags: u32,
}

type FnVkGetInstanceProcAddr =
    unsafe extern "C" fn(VkInstance, *const c_char) -> *const c_void;
type FnVkCreateInstance = unsafe extern "C" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> VkResult;
type FnVkDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
type FnVkEnumeratePhysicalDevices = unsafe extern "C" fn(
    VkInstance,
    *mut u32,
    *mut VkPhysicalDevice,
) -> VkResult;
type FnVkGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type FnVkGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type FnVkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type FnVkEnumerateDeviceExtensionProperties = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const c_char,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;
type FnVkCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
type FnVkDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type FnVkGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
type FnVkCreateBuffer = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type FnVkDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type FnVkGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type FnVkAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type FnVkFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type FnVkBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> VkResult;
type FnVkMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    u64,
    u64,
    u32,
    *mut *mut c_void,
) -> VkResult;
type FnVkUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
type FnVkCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type FnVkDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
type FnVkCreateDescriptorSetLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
type FnVkDestroyDescriptorSetLayout =
    unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type FnVkCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type FnVkDestroyPipelineLayout =
    unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
type FnVkCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type FnVkDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
type FnVkCreateDescriptorPool = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
type FnVkDestroyDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
type FnVkAllocateDescriptorSets = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
type FnVkUpdateDescriptorSets = unsafe extern "C" fn(
    VkDevice,
    u32,
    *const VkWriteDescriptorSet,
    u32,
    *const c_void,
);
type FnVkCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type FnVkDestroyCommandPool =
    unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
type FnVkAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type FnVkBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type FnVkEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
type FnVkCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, c_int, VkPipeline);
type FnVkCmdBindDescriptorSets = unsafe extern "C" fn(
    VkCommandBuffer,
    c_int,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
type FnVkCmdPushConstants = unsafe extern "C" fn(
    VkCommandBuffer,
    VkPipelineLayout,
    u32,
    u32,
    u32,
    *const c_void,
);
type FnVkCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
type FnVkQueueSubmit =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type FnVkCreateFence = unsafe extern "C" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
type FnVkDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
type FnVkWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, u32, u64) -> VkResult;

struct VulkanApi {
    _lib: *mut c_void,
    vk_create_instance: FnVkCreateInstance,
    vk_destroy_instance: FnVkDestroyInstance,
    vk_enumerate_physical_devices: FnVkEnumeratePhysicalDevices,
    vk_get_physical_device_properties: FnVkGetPhysicalDeviceProperties,
    vk_get_physical_device_memory_properties: FnVkGetPhysicalDeviceMemoryProperties,
    vk_get_physical_device_queue_family_properties: FnVkGetPhysicalDeviceQueueFamilyProperties,
    vk_enumerate_device_extension_properties: FnVkEnumerateDeviceExtensionProperties,
    vk_create_device: FnVkCreateDevice,
    vk_destroy_device: FnVkDestroyDevice,
    vk_get_device_queue: FnVkGetDeviceQueue,
    vk_create_buffer: FnVkCreateBuffer,
    vk_destroy_buffer: FnVkDestroyBuffer,
    vk_get_buffer_memory_requirements: FnVkGetBufferMemoryRequirements,
    vk_allocate_memory: FnVkAllocateMemory,
    vk_free_memory: FnVkFreeMemory,
    vk_bind_buffer_memory: FnVkBindBufferMemory,
    vk_map_memory: FnVkMapMemory,
    vk_unmap_memory: FnVkUnmapMemory,
    vk_create_shader_module: FnVkCreateShaderModule,
    vk_destroy_shader_module: FnVkDestroyShaderModule,
    vk_create_descriptor_set_layout: FnVkCreateDescriptorSetLayout,
    vk_destroy_descriptor_set_layout: FnVkDestroyDescriptorSetLayout,
    vk_create_pipeline_layout: FnVkCreatePipelineLayout,
    vk_destroy_pipeline_layout: FnVkDestroyPipelineLayout,
    vk_create_compute_pipelines: FnVkCreateComputePipelines,
    vk_destroy_pipeline: FnVkDestroyPipeline,
    vk_create_descriptor_pool: FnVkCreateDescriptorPool,
    vk_destroy_descriptor_pool: FnVkDestroyDescriptorPool,
    vk_allocate_descriptor_sets: FnVkAllocateDescriptorSets,
    vk_update_descriptor_sets: FnVkUpdateDescriptorSets,
    vk_create_command_pool: FnVkCreateCommandPool,
    vk_destroy_command_pool: FnVkDestroyCommandPool,
    vk_allocate_command_buffers: FnVkAllocateCommandBuffers,
    vk_begin_command_buffer: FnVkBeginCommandBuffer,
    vk_end_command_buffer: FnVkEndCommandBuffer,
    vk_cmd_bind_pipeline: FnVkCmdBindPipeline,
    vk_cmd_bind_descriptor_sets: FnVkCmdBindDescriptorSets,
    vk_cmd_push_constants: FnVkCmdPushConstants,
    vk_cmd_dispatch: FnVkCmdDispatch,
    vk_queue_submit: FnVkQueueSubmit,
    vk_create_fence: FnVkCreateFence,
    vk_destroy_fence: FnVkDestroyFence,
    vk_wait_for_fences: FnVkWaitForFences,
}

unsafe impl Send for VulkanApi {}
unsafe impl Sync for VulkanApi {}

static VULKAN_API: OnceLock<Result<VulkanApi, String>> = OnceLock::new();

#[cfg(unix)]
unsafe fn open_vulkan_lib() -> Option<*mut c_void> {
    #[cfg(target_os = "macos")]
    let candidates: &[&str] = &[
        "libvulkan.1.dylib",
        "libvulkan.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
        "libMoltenVK.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
    ];
    #[cfg(not(target_os = "macos"))]
    let candidates: &[&str] = &["libvulkan.so.1", "libvulkan.so"];

    for &path in candidates {
        let Ok(c_path) = CString::new(path) else {
            continue;
        };
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            return Some(handle);
        }
    }
    None
}

#[cfg(not(unix))]
unsafe fn open_vulkan_lib() -> Option<*mut c_void> {
    None
}

unsafe fn load_sym<T>(
    lib: *mut c_void,
    get_proc: Option<FnVkGetInstanceProcAddr>,
    inst: VkInstance,
    name: &str,
) -> Result<T, String> {
    let c_name = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    #[cfg(unix)]
    let ptr = {
        let mut p = if let Some(gipa) = get_proc {
            unsafe { gipa(inst, c_name.as_ptr()) as *mut c_void }
        } else {
            ptr::null_mut()
        };
        if p.is_null() {
            p = unsafe { libc::dlsym(lib, c_name.as_ptr()) };
        }
        p
    };
    #[cfg(not(unix))]
    let ptr = {
        let _ = lib;
        if let Some(gipa) = get_proc {
            unsafe { gipa(inst, c_name.as_ptr()) as *mut c_void }
        } else {
            ptr::null_mut()
        }
    };
    if ptr.is_null() {
        return Err(format!("missing Vulkan symbol {name}"));
    }
    Ok(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

fn vulkan_api() -> Result<&'static VulkanApi, QuantError> {
    let res = VULKAN_API.get_or_init(|| unsafe {
        let Some(lib) = open_vulkan_lib() else {
            return Err("Vulkan loader library not found via dlopen".into());
        };
        let gipa: FnVkGetInstanceProcAddr = load_sym(lib, None, ptr::null_mut(), "vkGetInstanceProcAddr")?;
        macro_rules! sym {
            ($n:expr) => {
                load_sym(lib, Some(gipa), ptr::null_mut(), $n)?
            };
        }
        Ok(VulkanApi {
            _lib: lib,
            vk_create_instance: sym!("vkCreateInstance"),
            vk_destroy_instance: sym!("vkDestroyInstance"),
            vk_enumerate_physical_devices: sym!("vkEnumeratePhysicalDevices"),
            vk_get_physical_device_properties: sym!("vkGetPhysicalDeviceProperties"),
            vk_get_physical_device_memory_properties: sym!("vkGetPhysicalDeviceMemoryProperties"),
            vk_get_physical_device_queue_family_properties: sym!(
                "vkGetPhysicalDeviceQueueFamilyProperties"
            ),
            vk_enumerate_device_extension_properties: sym!(
                "vkEnumerateDeviceExtensionProperties"
            ),
            vk_create_device: sym!("vkCreateDevice"),
            vk_destroy_device: sym!("vkDestroyDevice"),
            vk_get_device_queue: sym!("vkGetDeviceQueue"),
            vk_create_buffer: sym!("vkCreateBuffer"),
            vk_destroy_buffer: sym!("vkDestroyBuffer"),
            vk_get_buffer_memory_requirements: sym!("vkGetBufferMemoryRequirements"),
            vk_allocate_memory: sym!("vkAllocateMemory"),
            vk_free_memory: sym!("vkFreeMemory"),
            vk_bind_buffer_memory: sym!("vkBindBufferMemory"),
            vk_map_memory: sym!("vkMapMemory"),
            vk_unmap_memory: sym!("vkUnmapMemory"),
            vk_create_shader_module: sym!("vkCreateShaderModule"),
            vk_destroy_shader_module: sym!("vkDestroyShaderModule"),
            vk_create_descriptor_set_layout: sym!("vkCreateDescriptorSetLayout"),
            vk_destroy_descriptor_set_layout: sym!("vkDestroyDescriptorSetLayout"),
            vk_create_pipeline_layout: sym!("vkCreatePipelineLayout"),
            vk_destroy_pipeline_layout: sym!("vkDestroyPipelineLayout"),
            vk_create_compute_pipelines: sym!("vkCreateComputePipelines"),
            vk_destroy_pipeline: sym!("vkDestroyPipeline"),
            vk_create_descriptor_pool: sym!("vkCreateDescriptorPool"),
            vk_destroy_descriptor_pool: sym!("vkDestroyDescriptorPool"),
            vk_allocate_descriptor_sets: sym!("vkAllocateDescriptorSets"),
            vk_update_descriptor_sets: sym!("vkUpdateDescriptorSets"),
            vk_create_command_pool: sym!("vkCreateCommandPool"),
            vk_destroy_command_pool: sym!("vkDestroyCommandPool"),
            vk_allocate_command_buffers: sym!("vkAllocateCommandBuffers"),
            vk_begin_command_buffer: sym!("vkBeginCommandBuffer"),
            vk_end_command_buffer: sym!("vkEndCommandBuffer"),
            vk_cmd_bind_pipeline: sym!("vkCmdBindPipeline"),
            vk_cmd_bind_descriptor_sets: sym!("vkCmdBindDescriptorSets"),
            vk_cmd_push_constants: sym!("vkCmdPushConstants"),
            vk_cmd_dispatch: sym!("vkCmdDispatch"),
            vk_queue_submit: sym!("vkQueueSubmit"),
            vk_create_fence: sym!("vkCreateFence"),
            vk_destroy_fence: sym!("vkDestroyFence"),
            vk_wait_for_fences: sym!("vkWaitForFences"),
        })
    });
    res.as_ref()
        .map_err(|msg| QuantError::CodecError(msg.clone()))
}

fn vk_check(rc: VkResult, op: &str) -> Result<(), QuantError> {
    if rc == VK_SUCCESS {
        Ok(())
    } else {
        Err(QuantError::CodecError(format!("{op} failed with VkResult({rc})")))
    }
}

fn create_vk_instance(api: &VulkanApi) -> Result<VkInstance, QuantError> {
    let app_name = CString::new("danlu").map_err(|e| QuantError::CodecError(e.to_string()))?;
    let engine_name =
        CString::new("danlu-vulkan").map_err(|e| QuantError::CodecError(e.to_string()))?;
    let app = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: engine_name.as_ptr(),
        engine_version: 1,
        api_version: (1 << 22) | (2 << 12),
    };
    let info = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: ptr::null(),
    };
    let mut inst: VkInstance = ptr::null_mut();
    let rc = unsafe { (api.vk_create_instance)(&info, ptr::null(), &mut inst) };
    vk_check(rc, "vkCreateInstance")?;
    Ok(inst)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    pub device_index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub device_type: i32,
    pub compute_queue_family: u32,
    pub supports_bda: bool,
    pub supports_dp4a: bool,
    pub supports_coopmat: bool,
}

pub fn vulkan_device_count() -> usize {
    let Ok(api) = vulkan_api() else {
        return 0;
    };
    let Ok(inst) = create_vk_instance(api) else {
        return 0;
    };
    let mut count = 0u32;
    let rc = unsafe { (api.vk_enumerate_physical_devices)(inst, &mut count, ptr::null_mut()) };
    unsafe { (api.vk_destroy_instance)(inst, ptr::null()) };
    if rc == VK_SUCCESS {
        count as usize
    } else {
        0
    }
}

pub fn probe_vulkan_device(device_index: usize) -> Result<VulkanDeviceInfo, QuantError> {
    let api = vulkan_api()?;
    let inst = create_vk_instance(api)?;
    let res = unsafe {
        let mut count = 0u32;
        vk_check(
            (api.vk_enumerate_physical_devices)(inst, &mut count, ptr::null_mut()),
            "vkEnumeratePhysicalDevices(count)",
        )?;
        if device_index >= count as usize {
            return Err(QuantError::CodecError(format!(
                "Vulkan device index {device_index} out of bounds (count={count})"
            )));
        }
        let mut devs = vec![ptr::null_mut(); count as usize];
        vk_check(
            (api.vk_enumerate_physical_devices)(inst, &mut count, devs.as_mut_ptr()),
            "vkEnumeratePhysicalDevices(list)",
        )?;
        let phys = devs[device_index];
        let mut props: VkPhysicalDeviceProperties = core::mem::zeroed();
        (api.vk_get_physical_device_properties)(phys, &mut props);
        let name = CStr::from_ptr(props.device_name.as_ptr())
            .to_string_lossy()
            .into_owned();

        let mut qf_count = 0u32;
        (api.vk_get_physical_device_queue_family_properties)(phys, &mut qf_count, ptr::null_mut());
        let mut qfs = vec![core::mem::zeroed::<VkQueueFamilyProperties>(); qf_count as usize];
        (api.vk_get_physical_device_queue_family_properties)(phys, &mut qf_count, qfs.as_mut_ptr());
        let compute_qf = qfs
            .iter()
            .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            .ok_or_else(|| QuantError::CodecError("Vulkan device lacks compute queue family".into()))?
            as u32;

        let mut ext_count = 0u32;
        let mut exts = Vec::new();
        if (api.vk_enumerate_device_extension_properties)(
            phys,
            ptr::null(),
            &mut ext_count,
            ptr::null_mut(),
        ) == VK_SUCCESS
            && ext_count > 0
        {
            exts.resize_with(ext_count as usize, || {
                core::mem::zeroed::<VkExtensionProperties>()
            });
            if (api.vk_enumerate_device_extension_properties)(
                phys,
                ptr::null(),
                &mut ext_count,
                exts.as_mut_ptr(),
            ) != VK_SUCCESS
            {
                exts.clear();
            }
        }
        let has_ext = |target: &str| {
            exts.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr())
                    .to_str()
                    .ok()
                    == Some(target)
            })
        };

        Ok(VulkanDeviceInfo {
            device_index,
            name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            api_version: props.api_version,
            device_type: props.device_type,
            compute_queue_family: compute_qf,
            supports_bda: has_ext("VK_KHR_buffer_device_address"),
            supports_dp4a: has_ext("VK_KHR_shader_integer_dot_product"),
            supports_coopmat: has_ext("VK_KHR_cooperative_matrix"),
        })
    };
    unsafe { (api.vk_destroy_instance)(inst, ptr::null()) };
    res
}

struct VulkanContextInner {
    api: &'static VulkanApi,
    inst: VkInstance,
    phys: VkPhysicalDevice,
    dev: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    desc_pool: VkDescriptorPool,
    info: VulkanDeviceInfo,
}

unsafe impl Send for VulkanContextInner {}
unsafe impl Sync for VulkanContextInner {}

impl Drop for VulkanContextInner {
    fn drop(&mut self) {
        unsafe {
            if self.desc_pool != 0 {
                (self.api.vk_destroy_descriptor_pool)(self.dev, self.desc_pool, ptr::null());
            }
            if !self.cmd_pool.is_null() {
                (self.api.vk_destroy_command_pool)(self.dev, self.cmd_pool, ptr::null());
            }
            if !self.dev.is_null() {
                (self.api.vk_destroy_device)(self.dev, ptr::null());
            }
            if !self.inst.is_null() {
                (self.api.vk_destroy_instance)(self.inst, ptr::null());
            }
        }
    }
}

#[derive(Clone)]
pub struct VulkanContext {
    inner: Arc<VulkanContextInner>,
}

pub struct VulkanBuffer {
    ctx: VulkanContext,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    size: usize,
    host_visible: bool,
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        unsafe {
            if self.buffer != 0 {
                (self.ctx.inner.api.vk_destroy_buffer)(
                    self.ctx.inner.dev,
                    self.buffer,
                    ptr::null(),
                );
            }
            if self.memory != 0 {
                (self.ctx.inner.api.vk_free_memory)(
                    self.ctx.inner.dev,
                    self.memory,
                    ptr::null(),
                );
            }
        }
    }
}

pub struct VulkanPipeline {
    ctx: VulkanContext,
    shader: VkShaderModule,
    desc_layout: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
}

impl Drop for VulkanPipeline {
    fn drop(&mut self) {
        unsafe {
            let api = self.ctx.inner.api;
            let dev = self.ctx.inner.dev;
            if self.pipeline != 0 {
                (api.vk_destroy_pipeline)(dev, self.pipeline, ptr::null());
            }
            if self.layout != 0 {
                (api.vk_destroy_pipeline_layout)(dev, self.layout, ptr::null());
            }
            if self.desc_layout != 0 {
                (api.vk_destroy_descriptor_set_layout)(dev, self.desc_layout, ptr::null());
            }
            if self.shader != 0 {
                (api.vk_destroy_shader_module)(dev, self.shader, ptr::null());
            }
        }
    }
}

impl VulkanContext {
    pub fn new(device_index: usize) -> Result<Self, QuantError> {
        let info = probe_vulkan_device(device_index)?;
        let api = vulkan_api()?;
        let inst = create_vk_instance(api)?;
        let mut count = 0u32;
        vk_check(
            unsafe { (api.vk_enumerate_physical_devices)(inst, &mut count, ptr::null_mut()) },
            "vkEnumeratePhysicalDevices",
        )?;
        let mut devs = vec![ptr::null_mut(); count as usize];
        vk_check(
            unsafe { (api.vk_enumerate_physical_devices)(inst, &mut count, devs.as_mut_ptr()) },
            "vkEnumeratePhysicalDevices",
        )?;
        let phys = devs[device_index];

        let prio = 1.0f32;
        let q_info = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: info.compute_queue_family,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dev_info = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &q_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut dev: VkDevice = ptr::null_mut();
        let rc = unsafe { (api.vk_create_device)(phys, &dev_info, ptr::null(), &mut dev) };
        if rc != VK_SUCCESS {
            unsafe { (api.vk_destroy_instance)(inst, ptr::null()) };
            return Err(QuantError::CodecError(format!("vkCreateDevice failed ({rc})")));
        }

        let mut queue: VkQueue = ptr::null_mut();
        unsafe { (api.vk_get_device_queue)(dev, info.compute_queue_family, 0, &mut queue) };

        let pool_info = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: info.compute_queue_family,
        };
        let mut cmd_pool: VkCommandPool = ptr::null_mut();
        vk_check(
            unsafe { (api.vk_create_command_pool)(dev, &pool_info, ptr::null(), &mut cmd_pool) },
            "vkCreateCommandPool",
        )?;

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 256,
        };
        let desc_pool_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 64,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut desc_pool: VkDescriptorPool = 0;
        vk_check(
            unsafe {
                (api.vk_create_descriptor_pool)(dev, &desc_pool_info, ptr::null(), &mut desc_pool)
            },
            "vkCreateDescriptorPool",
        )?;

        Ok(Self {
            inner: Arc::new(VulkanContextInner {
                api,
                inst,
                phys,
                dev,
                queue,
                cmd_pool,
                desc_pool,
                info,
            }),
        })
    }

    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.inner.info
    }

    fn find_memory_type(&self, type_bits: u32, req_flags: u32) -> Result<u32, QuantError> {
        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { core::mem::zeroed() };
        unsafe {
            (self.inner.api.vk_get_physical_device_memory_properties)(
                self.inner.phys,
                &mut mem_props,
            );
        }
        for i in 0..mem_props.memory_type_count {
            if (type_bits & (1u32 << i)) != 0
                && (mem_props.memory_types[i as usize].property_flags & req_flags) == req_flags
            {
                return Ok(i);
            }
        }
        Err(QuantError::CodecError(
            "no matching Vulkan memory type found".into(),
        ))
    }

    pub fn alloc_buffer(&self, size: usize, host_visible: bool) -> Result<VulkanBuffer, QuantError> {
        let size = size.max(4);
        let api = self.inner.api;
        let dev = self.inner.dev;
        let b_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: size as u64,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        vk_check(
            unsafe { (api.vk_create_buffer)(dev, &b_info, ptr::null(), &mut buffer) },
            "vkCreateBuffer",
        )?;

        let mut req: VkMemoryRequirements = unsafe { core::mem::zeroed() };
        unsafe { (api.vk_get_buffer_memory_requirements)(dev, buffer, &mut req) };
        let flags = if host_visible {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        } else {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        };
        let mem_idx = self.find_memory_type(req.memory_type_bits, flags)?;
        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: mem_idx,
            _pad: 0,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = unsafe { (api.vk_allocate_memory)(dev, &alloc_info, ptr::null(), &mut memory) };
        if rc != VK_SUCCESS {
            unsafe { (api.vk_destroy_buffer)(dev, buffer, ptr::null()) };
            return Err(QuantError::CodecError(format!("vkAllocateMemory failed ({rc})")));
        }
        let bind_rc = unsafe { (api.vk_bind_buffer_memory)(dev, buffer, memory, 0) };
        if bind_rc != VK_SUCCESS {
            unsafe {
                (api.vk_free_memory)(dev, memory, ptr::null());
                (api.vk_destroy_buffer)(dev, buffer, ptr::null());
            }
            return Err(QuantError::CodecError(format!(
                "vkBindBufferMemory failed ({bind_rc})"
            )));
        }

        Ok(VulkanBuffer {
            ctx: self.clone(),
            buffer,
            memory,
            size,
            host_visible,
        })
    }

    pub fn create_compute_pipeline(
        &self,
        spirv_words: &[u32],
        entry_name: &str,
        num_storage_bindings: u32,
        push_constant_bytes: u32,
    ) -> Result<VulkanPipeline, QuantError> {
        let _summary = validate_spirv_module(spirv_words)?;
        let api = self.inner.api;
        let dev = self.inner.dev;

        let sm_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: core::mem::size_of_val(spirv_words),
            p_code: spirv_words.as_ptr(),
        };
        let mut shader: VkShaderModule = 0;
        vk_check(
            unsafe { (api.vk_create_shader_module)(dev, &sm_info, ptr::null(), &mut shader) },
            "vkCreateShaderModule",
        )?;

        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_storage_bindings)
            .map(|b_idx| VkDescriptorSetLayoutBinding {
                binding: b_idx,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let ds_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: if bindings.is_empty() {
                ptr::null()
            } else {
                bindings.as_ptr()
            },
        };
        let mut desc_layout: VkDescriptorSetLayout = 0;
        let ds_rc = unsafe {
            (api.vk_create_descriptor_set_layout)(dev, &ds_info, ptr::null(), &mut desc_layout)
        };
        if ds_rc != VK_SUCCESS {
            unsafe { (api.vk_destroy_shader_module)(dev, shader, ptr::null()) };
            return Err(QuantError::CodecError(format!(
                "vkCreateDescriptorSetLayout failed ({ds_rc})"
            )));
        }

        let pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: push_constant_bytes,
        };
        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &desc_layout,
            push_constant_range_count: u32::from(push_constant_bytes > 0),
            p_push_constant_ranges: if push_constant_bytes > 0 {
                &pc_range
            } else {
                ptr::null()
            },
        };
        let mut layout: VkPipelineLayout = 0;
        let pl_rc =
            unsafe { (api.vk_create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut layout) };
        if pl_rc != VK_SUCCESS {
            unsafe {
                (api.vk_destroy_descriptor_set_layout)(dev, desc_layout, ptr::null());
                (api.vk_destroy_shader_module)(dev, shader, ptr::null());
            }
            return Err(QuantError::CodecError(format!(
                "vkCreatePipelineLayout failed ({pl_rc})"
            )));
        }

        let c_entry = CString::new(entry_name).map_err(|e| QuantError::CodecError(e.to_string()))?;
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader,
                p_name: c_entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
            _pad: 0,
        };
        let mut pipeline: VkPipeline = 0;
        let cp_rc = unsafe {
            (api.vk_create_compute_pipelines)(dev, 0, 1, &cp_info, ptr::null(), &mut pipeline)
        };
        if cp_rc != VK_SUCCESS {
            unsafe {
                (api.vk_destroy_pipeline_layout)(dev, layout, ptr::null());
                (api.vk_destroy_descriptor_set_layout)(dev, desc_layout, ptr::null());
                (api.vk_destroy_shader_module)(dev, shader, ptr::null());
            }
            return Err(QuantError::CodecError(format!(
                "vkCreateComputePipelines failed ({cp_rc})"
            )));
        }

        Ok(VulkanPipeline {
            ctx: self.clone(),
            shader,
            desc_layout,
            layout,
            pipeline,
        })
    }

    pub fn dispatch_compute(
        &self,
        pipe: &VulkanPipeline,
        buffers: &[&VulkanBuffer],
        push_constants: &[u8],
        grid: [u32; 3],
    ) -> Result<(), QuantError> {
        let api = self.inner.api;
        let dev = self.inner.dev;
        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.inner.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &pipe.desc_layout,
        };
        let mut desc_set: VkDescriptorSet = 0;
        vk_check(
            unsafe { (api.vk_allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) },
            "vkAllocateDescriptorSets",
        )?;

        let buf_infos: Vec<VkDescriptorBufferInfo> = buffers
            .iter()
            .map(|b| VkDescriptorBufferInfo {
                buffer: b.buffer,
                offset: 0,
                range: b.size as u64,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(i, bi)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: bi,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        if !writes.is_empty() {
            unsafe {
                (api.vk_update_descriptor_sets)(
                    dev,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
        }

        let cb_alloc = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: self.inner.cmd_pool,
            level: 0,
            command_buffer_count: 1,
        };
        let mut cmd: VkCommandBuffer = ptr::null_mut();
        vk_check(
            unsafe { (api.vk_allocate_command_buffers)(dev, &cb_alloc, &mut cmd) },
            "vkAllocateCommandBuffers",
        )?;

        let begin = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        vk_check(
            unsafe { (api.vk_begin_command_buffer)(cmd, &begin) },
            "vkBeginCommandBuffer",
        )?;
        unsafe {
            (api.vk_cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            (api.vk_cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            if !push_constants.is_empty() {
                (api.vk_cmd_push_constants)(
                    cmd,
                    pipe.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push_constants.len() as u32,
                    push_constants.as_ptr().cast(),
                );
            }
            (api.vk_cmd_dispatch)(cmd, grid[0], grid[1], grid[2]);
        }
        vk_check(
            unsafe { (api.vk_end_command_buffer)(cmd) },
            "vkEndCommandBuffer",
        )?;

        let fence_info = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        vk_check(
            unsafe { (api.vk_create_fence)(dev, &fence_info, ptr::null(), &mut fence) },
            "vkCreateFence",
        )?;
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let sub_rc = unsafe { (api.vk_queue_submit)(self.inner.queue, 1, &submit, fence) };
        if sub_rc == VK_SUCCESS {
            let wait_rc =
                unsafe { (api.vk_wait_for_fences)(dev, 1, &fence, 1, 10_000_000_000) };
            unsafe { (api.vk_destroy_fence)(dev, fence, ptr::null()) };
            vk_check(wait_rc, "vkWaitForFences")?;
        } else {
            unsafe { (api.vk_destroy_fence)(dev, fence, ptr::null()) };
            vk_check(sub_rc, "vkQueueSubmit")?;
        }
        Ok(())
    }
}

impl VulkanBuffer {
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn write_bytes(&self, src: &[u8]) -> Result<(), QuantError> {
        if !self.host_visible {
            return Err(QuantError::CodecError(
                "VulkanBuffer::write_bytes requires host_visible buffer".into(),
            ));
        }
        if src.len() > self.size {
            return Err(QuantError::InvalidShape(format!(
                "write len {} exceeds buffer size {}",
                src.len(),
                self.size
            )));
        }
        let api = self.ctx.inner.api;
        let dev = self.ctx.inner.dev;
        let mut mapped: *mut c_void = ptr::null_mut();
        vk_check(
            unsafe { (api.vk_map_memory)(dev, self.memory, 0, src.len() as u64, 0, &mut mapped) },
            "vkMapMemory",
        )?;
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), mapped.cast::<u8>(), src.len());
            (api.vk_unmap_memory)(dev, self.memory);
        }
        Ok(())
    }

    pub fn read_bytes(&self, dst: &mut [u8]) -> Result<(), QuantError> {
        if !self.host_visible {
            return Err(QuantError::CodecError(
                "VulkanBuffer::read_bytes requires host_visible buffer".into(),
            ));
        }
        if dst.len() > self.size {
            return Err(QuantError::InvalidShape(format!(
                "read len {} exceeds buffer size {}",
                dst.len(),
                self.size
            )));
        }
        let api = self.ctx.inner.api;
        let dev = self.ctx.inner.dev;
        let mut mapped: *mut c_void = ptr::null_mut();
        vk_check(
            unsafe { (api.vk_map_memory)(dev, self.memory, 0, dst.len() as u64, 0, &mut mapped) },
            "vkMapMemory",
        )?;
        unsafe {
            ptr::copy_nonoverlapping(mapped.cast::<u8>(), dst.as_mut_ptr(), dst.len());
            (api.vk_unmap_memory)(dev, self.memory);
        }
        Ok(())
    }
}
