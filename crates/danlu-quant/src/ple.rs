use crate::blocks::{BlockIq4Nl, BlockQ4_0, BlockQ8_0, QuantFormat, UE4M3_LUT, encode_ue4m3};
use crate::checkpoint::{
    DEFAULT_GGUF_ALIGNMENT, GGUF_MAGIC, GgmlType, MAX_ARRAY, MAX_ARRAY_DEPTH, MAX_DIMS, MAX_KV,
    MAX_SPLITS, MAX_STRING, MAX_TENSORS, QuantError, SafetensorsArchive, TensorSource,
};
use danlu_ir::model::DType;
use bytemuck::{Pod, Zeroable, pod_read_unaligned};
use half::{bf16, f16};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const PLE_NGRAM_HEADS: usize = 16;
pub const PLE_HEADS_PER_ORDER: usize = 8;
pub const PLE_SHARDS: usize = 128;
pub const PLE_ROW_BYTES: usize = 128;
pub const PLE_TOKEN_BYTES: usize = PLE_NGRAM_HEADS * PLE_ROW_BYTES; // 2048
pub const PLE_INT4_SUBBLOCK_ELEMS: usize = 32;
pub const PLE_INT4_SUBBLOCKS: usize = PLE_ROW_BYTES / PLE_INT4_SUBBLOCK_ELEMS; // 4
pub const PLE_INT4_ROW_BYTES: usize = 72; // 4 * 2 B f16 scales + 64 B packed nibbles
pub const PLE_INT4_TOKEN_BYTES: usize = PLE_NGRAM_HEADS * PLE_INT4_ROW_BYTES; // 1152
pub const PLE_INT4_SHRINKAGE_RATIO: f64 = (PLE_ROW_BYTES as f64) / (PLE_INT4_ROW_BYTES as f64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramHistory {
    pub prev1: i32,
    pub prev2: i32,
}

impl NgramHistory {
    pub const fn new(eos: i32) -> Self {
        Self {
            prev1: eos,
            prev2: eos,
        }
    }

    pub fn advance(&self, tokens: &[i32], eos: i32) -> Self {
        if tokens.is_empty() {
            return *self;
        }
        if tokens.len() == 1 {
            return Self {
                prev1: tokens[0],
                prev2: if self.prev1 == eos { eos } else { self.prev1 },
            };
        }
        Self {
            prev1: tokens[tokens.len() - 1],
            prev2: tokens[tokens.len() - 2],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PleParams {
    pub multipliers: [i64; 3],
    pub head_sizes: [i64; PLE_NGRAM_HEADS],
    pub head_offsets: [i64; PLE_NGRAM_HEADS],
    pub weight_scale: f32,
    pub shard_rows: u64,
    pub total_rows: u64,
    pub eos: i32,
}

impl PleParams {
    pub fn compute_row_ids(&self, tokens: &[i32], history: NgramHistory, out_rows: &mut [u64]) -> Result<(), QuantError> {
        let need = tokens.len() * PLE_NGRAM_HEADS;
        if out_rows.len() < need {
            return Err(QuantError::InvalidShape(format!(
                "PLE out_rows len {} < needed {need}",
                out_rows.len()
            )));
        }
        let mut prev1 = history.prev1;
        let mut prev2 = history.prev2;
        let [m0, m1, m2] = self.multipliers;
        for (t, &x0) in tokens.iter().enumerate() {
            let h1 = prev1;
            let h2 = if prev1 == self.eos { self.eos } else { prev2 };
            let mixed2 = (x0 as i64).wrapping_mul(m0) ^ (h1 as i64).wrapping_mul(m1);
            let mixed3 = mixed2 ^ (h2 as i64).wrapping_mul(m2);
            let row = &mut out_rows[t * PLE_NGRAM_HEADS..(t + 1) * PLE_NGRAM_HEADS];
            for (h, slot) in row.iter_mut().enumerate().take(PLE_HEADS_PER_ORDER) {
                *slot = (mixed2.rem_euclid(self.head_sizes[h]) + self.head_offsets[h]) as u64;
            }
            for (h, slot) in row
                .iter_mut()
                .enumerate()
                .take(PLE_NGRAM_HEADS)
                .skip(PLE_HEADS_PER_ORDER)
            {
                *slot = (mixed3.rem_euclid(self.head_sizes[h]) + self.head_offsets[h]) as u64;
            }
            prev2 = prev1;
            prev1 = x0;
        }
        Ok(())
    }
}

/// Zero-VRAM host-RAM mmap store for Qwen4-35B-A3B 128-shard FP8 PLE n-gram tables.
pub struct HostPleStore {
    params: PleParams,
    mmaps: Vec<Mmap>,
    shard_locs: [(u16, usize); PLE_SHARDS],
}

impl HostPleStore {
    pub fn open(
        dir: &Path,
        main_archive: &SafetensorsArchive,
        eos: i32,
    ) -> Result<Self, QuantError> {
        const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.";

        let ple_file = dir.join("model-fp8-mtp-ple.safetensors");
        let ple_archive = if ple_file.is_file() {
            Some(SafetensorsArchive::open(&ple_file)?)
        } else {
            None
        };

        let find_bytes = |name: &str| -> Result<(DType, Vec<u64>, &[u8]), QuantError> {
            if let Some(meta) = main_archive.tensor_meta(name) {
                let bytes = main_archive.tensor_bytes(name)?;
                let dtype = meta.dtype.ok_or_else(|| QuantError::InvalidDType(name.into()))?;
                return Ok((dtype, meta.shape.clone(), bytes));
            }
            if let Some(ref pa) = ple_archive
                && let Some(meta) = pa.tensor_meta(name)
            {
                let bytes = pa.tensor_bytes(name)?;
                let dtype = meta.dtype.ok_or_else(|| QuantError::InvalidDType(name.into()))?;
                return Ok((dtype, meta.shape.clone(), bytes));
            }
            Err(QuantError::MissingTensor(name.to_string()))
        };

        let read_i64_slice = |name: &str, out: &mut [i64]| -> Result<(), QuantError> {
            let (dt, _shape, bytes) = find_bytes(name)?;
            if dt != DType::I64 || bytes.len() != out.len() * 8 {
                return Err(QuantError::InvalidShape(format!(
                    "PLE tensor {name} expected I64 x {}, got {dt:?} ({} B)",
                    out.len(),
                    bytes.len()
                )));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let raw: [u8; 8] = bytes[i * 8..(i + 1) * 8].try_into().unwrap();
                *dst = i64::from_le_bytes(raw);
            }
            Ok(())
        };

        let mut multipliers = [0i64; 3];
        let mut head_sizes = [0i64; PLE_NGRAM_HEADS];
        let mut head_offsets = [0i64; PLE_NGRAM_HEADS];
        read_i64_slice(&format!("{PREFIX}layer_multipliers"), &mut multipliers)?;
        read_i64_slice(&format!("{PREFIX}ngram_heads_vocab_sizes"), &mut head_sizes)?;
        read_i64_slice(&format!("{PREFIX}ngram_heads_offsets"), &mut head_offsets)?;

        let (ws_dt, _ws_shape, ws_bytes) = find_bytes(&format!("{PREFIX}ngram_embedding.weight_scale"))?;
        let weight_scale = match (ws_dt, ws_bytes.len()) {
            (DType::F32, 4) => f32::from_le_bytes(ws_bytes.try_into().unwrap()),
            (DType::Bf16, 2) => {
                bf16::from_bits(u16::from_le_bytes(ws_bytes.try_into().unwrap())).to_f32()
            }
            _ => {
                return Err(QuantError::InvalidDType(format!(
                    "PLE weight_scale unsupported: {ws_dt:?} ({} B)",
                    ws_bytes.len()
                )));
            }
        };

        // Prefer standalone model-fp8-mtp-ple.safetensors when present; otherwise read sharded PLE tensors from main_archive.
        let first_shard_name = format!("{PREFIX}ngram_embedding.shard_0.weight");
        let shard_archive = if let Some(ref pa) = ple_archive
            && pa.tensor_meta(&first_shard_name).is_some()
        {
            pa
        } else if main_archive.tensor_meta(&first_shard_name).is_some() {
            main_archive
        } else {
            return Err(QuantError::MissingTensor(first_shard_name));
        };

        let mut file_to_mmap = HashMap::<usize, u16>::new();
        let mut mmaps = Vec::<Mmap>::new();
        let mut shard_locs = [(0u16, 0usize); PLE_SHARDS];
        let mut shard_rows = 0u64;
        for (s, slot) in shard_locs.iter_mut().enumerate() {
            let name = format!("{PREFIX}ngram_embedding.shard_{s}.weight");
            let meta = shard_archive
                .tensor_meta(&name)
                .ok_or_else(|| QuantError::MissingTensor(name.clone()))?;
            if meta.dtype != Some(DType::F8E4m3)
                || meta.shape.len() != 2
                || meta.shape[1] != PLE_ROW_BYTES as u64
            {
                return Err(QuantError::InvalidShape(format!(
                    "unexpected PLE shard {name}: {:?} {:?}",
                    meta.dtype, meta.shape
                )));
            }
            if s == 0 {
                shard_rows = meta.shape[0];
            } else if meta.shape[0] != shard_rows {
                return Err(QuantError::InvalidShape(format!(
                    "unequal shard row count in {name}"
                )));
            }
            let mmap_idx = match file_to_mmap.get(&meta.range.file_index).copied() {
                Some(idx) => idx,
                None => {
                    let path = shard_archive
                        .shard_path(meta.range.file_index)
                        .unwrap_or(ple_file.as_path());
                    let file = File::open(path)?;
                    // SAFETY: shard file is opened read-only and immutable for lifetime of HostPleStore.
                    let mmap = unsafe { Mmap::map(&file)? };
                    let idx = u16::try_from(mmaps.len())
                        .map_err(|_| QuantError::OutOfBounds("PLE mmap count overflow".into()))?;
                    mmaps.push(mmap);
                    file_to_mmap.insert(meta.range.file_index, idx);
                    idx
                }
            };
            let off = usize::try_from(meta.range.offset)
                .map_err(|_| QuantError::OutOfBounds("PLE shard offset overflow".into()))?;
            let len = usize::try_from(meta.range.len)
                .map_err(|_| QuantError::OutOfBounds("PLE shard len overflow".into()))?;
            if off.saturating_add(len) > mmaps[mmap_idx as usize].len() {
                return Err(QuantError::OutOfBounds(format!("PLE shard {s} out of bounds")));
            }
            *slot = (mmap_idx, off);
        }

        let total_rows = shard_rows
            .checked_mul(PLE_SHARDS as u64)
            .ok_or_else(|| QuantError::OutOfBounds("PLE total_rows overflow".into()))?;
        for h in 0..PLE_NGRAM_HEADS {
            if head_sizes[h] <= 0
                || head_offsets[h] < 0
                || (head_offsets[h] + head_sizes[h]) as u64 > total_rows
            {
                return Err(QuantError::OutOfBounds(format!(
                    "PLE head {h} offset/size out of bounds"
                )));
            }
        }

        Ok(Self {
            params: PleParams {
                multipliers,
                head_sizes,
                head_offsets,
                weight_scale,
                shard_rows,
                total_rows,
                eos,
            },
            mmaps,
            shard_locs,
        })
    }

    pub const fn params(&self) -> &PleParams {
        &self.params
    }

    pub fn table_bytes(&self) -> u64 {
        self.params.total_rows * PLE_ROW_BYTES as u64
    }

    /// Gathers T tokens * 16 heads * 128 B = T * 2048 bytes into caller buffer (zero heap alloc).
    pub fn gather_tokens(
        &self,
        tokens: &[i32],
        history: NgramHistory,
        row_ids_scratch: &mut [u64],
        out_fp8_bytes: &mut [u8],
    ) -> Result<NgramHistory, QuantError> {
        let need_bytes = tokens.len() * PLE_TOKEN_BYTES;
        if out_fp8_bytes.len() < need_bytes {
            return Err(QuantError::InvalidShape(format!(
                "PLE output buf {} < {need_bytes}",
                out_fp8_bytes.len()
            )));
        }
        self.params
            .compute_row_ids(tokens, history, row_ids_scratch)?;
        let shard_rows = self.params.shard_rows as usize;
        for (i, &global_row) in row_ids_scratch[..tokens.len() * PLE_NGRAM_HEADS]
            .iter()
            .enumerate()
        {
            let r = global_row as usize;
            let shard = r / shard_rows;
            let local_row = r - shard * shard_rows;
            let (mmap_idx, shard_off) = self.shard_locs[shard];
            let src_start = shard_off + local_row * PLE_ROW_BYTES;
            let dst_start = i * PLE_ROW_BYTES;
            out_fp8_bytes[dst_start..dst_start + PLE_ROW_BYTES]
                .copy_from_slice(&self.mmaps[mmap_idx as usize][src_start..src_start + PLE_ROW_BYTES]);
        }
        Ok(history.advance(tokens, self.params.eos))
    }

    /// Gathers and quantizes T tokens into mid-tread INT4 rows (T * 16 * 72 = T * 1152 bytes, 1.78x smaller).
    pub fn gather_tokens_int4(
        &self,
        tokens: &[i32],
        history: NgramHistory,
        row_ids_scratch: &mut [u64],
        out_int4_bytes: &mut [u8],
    ) -> Result<NgramHistory, QuantError> {
        let need_bytes = tokens.len() * PLE_INT4_TOKEN_BYTES;
        if out_int4_bytes.len() < need_bytes {
            return Err(QuantError::InvalidShape(format!(
                "PLE INT4 output buf {} < {need_bytes}",
                out_int4_bytes.len()
            )));
        }
        self.params
            .compute_row_ids(tokens, history, row_ids_scratch)?;
        let shard_rows = self.params.shard_rows as usize;
        for (i, &global_row) in row_ids_scratch[..tokens.len() * PLE_NGRAM_HEADS]
            .iter()
            .enumerate()
        {
            let r = global_row as usize;
            let shard = r / shard_rows;
            let local_row = r - shard * shard_rows;
            let (mmap_idx, shard_off) = self.shard_locs[shard];
            let src_start = shard_off + local_row * PLE_ROW_BYTES;
            let src_slice = &self.mmaps[mmap_idx as usize][src_start..src_start + PLE_ROW_BYTES];
            let src_arr: &[u8; PLE_ROW_BYTES] = src_slice
                .try_into()
                .map_err(|_| QuantError::InvalidShape("PLE FP8 row slice mismatch".into()))?;
            let encoded = encode_ple_row_int4_from_fp8(src_arr, self.params.weight_scale);
            let dst_start = i * PLE_INT4_ROW_BYTES;
            out_int4_bytes[dst_start..dst_start + PLE_INT4_ROW_BYTES]
                .copy_from_slice(bytemuck::bytes_of(&encoded));
        }
        Ok(history.advance(tokens, self.params.eos))
    }

    /// Compresses the full FP8 PLE table into a packed 72 B/row mid-tread INT4 host buffer.
    pub fn compress_table_int4(&self) -> Result<Vec<u8>, QuantError> {
        let total = usize::try_from(self.params.total_rows)
            .map_err(|_| QuantError::OutOfBounds("PLE total_rows overflow".into()))?;
        let out_len = total
            .checked_mul(PLE_INT4_ROW_BYTES)
            .ok_or_else(|| QuantError::OutOfBounds("PLE INT4 table size overflow".into()))?;
        let mut out = vec![0u8; out_len];
        let shard_rows = self.params.shard_rows as usize;
        for (s, &(mmap_idx, shard_off)) in self.shard_locs.iter().enumerate() {
            let map = &self.mmaps[mmap_idx as usize];
            for local_row in 0..shard_rows {
                let global_row = s * shard_rows + local_row;
                let src_start = shard_off + local_row * PLE_ROW_BYTES;
                let src_arr: &[u8; PLE_ROW_BYTES] = map[src_start..src_start + PLE_ROW_BYTES]
                    .try_into()
                    .map_err(|_| QuantError::InvalidShape("PLE FP8 row slice mismatch".into()))?;
                let encoded = encode_ple_row_int4_from_fp8(src_arr, self.params.weight_scale);
                let dst_start = global_row * PLE_INT4_ROW_BYTES;
                out[dst_start..dst_start + PLE_INT4_ROW_BYTES]
                    .copy_from_slice(bytemuck::bytes_of(&encoded));
            }
        }
        Ok(out)
    }
}

/// 72-byte mid-tread symmetric INT4 PLE row (`4 x 32` elements, `f16` scale per sub-block).
/// Shrinks 128 B FP8 E4M3 rows to 72 B (1.78x) while preserving exact zero at nibble value 8.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PleInt4Row {
    pub scales: [u16; PLE_INT4_SUBBLOCKS],
    pub qs: [u8; PLE_ROW_BYTES / 2],
}

const _: () = assert!(std::mem::size_of::<PleInt4Row>() == PLE_INT4_ROW_BYTES);

#[inline]
pub fn e4m3fn_to_f32(b: u8) -> f32 {
    let mag = UE4M3_LUT[(b & 0x7F) as usize];
    if (b & 0x80) != 0 { -mag } else { mag }
}

#[inline]
pub fn f32_to_e4m3fn(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let mag = encode_ue4m3(v.abs());
    if v < 0.0 && mag != 0 {
        mag | 0x80
    } else {
        mag
    }
}

pub fn encode_ple_row_int4(src: &[f32; PLE_ROW_BYTES]) -> PleInt4Row {
    let mut scales = [0u16; PLE_INT4_SUBBLOCKS];
    let mut qs = [0x88u8; PLE_ROW_BYTES / 2];
    for g in 0..PLE_INT4_SUBBLOCKS {
        let sub = &src[g * PLE_INT4_SUBBLOCK_ELEMS..(g + 1) * PLE_INT4_SUBBLOCK_ELEMS];
        let mut amax = 0.0f32;
        for &v in sub {
            if v.is_finite() {
                amax = amax.max(v.abs());
            }
        }
        if amax == 0.0 {
            continue;
        }
        let d_f16 = f16::from_f32(amax / 7.0);
        let d = d_f16.to_f32();
        if d == 0.0 || !d.is_finite() {
            continue;
        }
        scales[g] = d_f16.to_bits();
        let inv_d = 1.0 / d;
        for j in 0..(PLE_INT4_SUBBLOCK_ELEMS / 2) {
            let x0 = sub[2 * j];
            let x1 = sub[2 * j + 1];
            let q0 = if x0.is_finite() {
                (x0 * inv_d).round().clamp(-7.0, 7.0) as i32 + 8
            } else {
                8
            };
            let q1 = if x1.is_finite() {
                (x1 * inv_d).round().clamp(-7.0, 7.0) as i32 + 8
            } else {
                8
            };
            qs[g * (PLE_INT4_SUBBLOCK_ELEMS / 2) + j] =
                ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
        }
    }
    PleInt4Row { scales, qs }
}

pub fn decode_ple_row_int4(row: &PleInt4Row, dst: &mut [f32; PLE_ROW_BYTES]) {
    for g in 0..PLE_INT4_SUBBLOCKS {
        let d = f16::from_bits(row.scales[g]).to_f32();
        let base_q = g * (PLE_INT4_SUBBLOCK_ELEMS / 2);
        let base_x = g * PLE_INT4_SUBBLOCK_ELEMS;
        for j in 0..(PLE_INT4_SUBBLOCK_ELEMS / 2) {
            let byte = row.qs[base_q + j];
            let q0 = (byte & 0x0F) as i32 - 8;
            let q1 = ((byte >> 4) & 0x0F) as i32 - 8;
            dst[base_x + 2 * j] = (q0 as f32) * d;
            dst[base_x + 2 * j + 1] = (q1 as f32) * d;
        }
    }
}

pub fn encode_ple_row_int4_from_fp8(
    src_fp8: &[u8; PLE_ROW_BYTES],
    weight_scale: f32,
) -> PleInt4Row {
    let mut vals = [0.0f32; PLE_ROW_BYTES];
    for (dst, &b) in vals.iter_mut().zip(src_fp8.iter()) {
        *dst = e4m3fn_to_f32(b) * weight_scale;
    }
    encode_ple_row_int4(&vals)
}

pub fn decode_ple_row_int4_to_bf16(row: &PleInt4Row, dst: &mut [u16; PLE_ROW_BYTES]) {
    let mut tmp = [0.0f32; PLE_ROW_BYTES];
    decode_ple_row_int4(row, &mut tmp);
    for (out, &v) in dst.iter_mut().zip(tmp.iter()) {
        *out = bf16::from_f32(v).to_bits();
    }
}

pub fn encode_ple_rows_int4(src_f32: &[f32], dst_bytes: &mut [u8]) -> Result<(), QuantError> {
    if !src_f32.len().is_multiple_of(PLE_ROW_BYTES) {
        return Err(QuantError::InvalidShape(format!(
            "PLE f32 input len {} not divisible by {PLE_ROW_BYTES}",
            src_f32.len()
        )));
    }
    let rows = src_f32.len() / PLE_ROW_BYTES;
    let need = rows * PLE_INT4_ROW_BYTES;
    if dst_bytes.len() != need {
        return Err(QuantError::InvalidShape(format!(
            "PLE INT4 output len {} != expected {need}",
            dst_bytes.len()
        )));
    }
    for r in 0..rows {
        let row_f32: &[f32; PLE_ROW_BYTES] = src_f32[r * PLE_ROW_BYTES..(r + 1) * PLE_ROW_BYTES]
            .try_into()
            .map_err(|_| QuantError::InvalidShape("PLE f32 row slice mismatch".into()))?;
        let encoded = encode_ple_row_int4(row_f32);
        dst_bytes[r * PLE_INT4_ROW_BYTES..(r + 1) * PLE_INT4_ROW_BYTES]
            .copy_from_slice(bytemuck::bytes_of(&encoded));
    }
    Ok(())
}

pub fn decode_ple_rows_int4(src_bytes: &[u8], dst_f32: &mut [f32]) -> Result<(), QuantError> {
    if !src_bytes.len().is_multiple_of(PLE_INT4_ROW_BYTES) {
        return Err(QuantError::InvalidShape(format!(
            "PLE INT4 input len {} not divisible by {PLE_INT4_ROW_BYTES}",
            src_bytes.len()
        )));
    }
    let rows = src_bytes.len() / PLE_INT4_ROW_BYTES;
    let need = rows * PLE_ROW_BYTES;
    if dst_f32.len() != need {
        return Err(QuantError::InvalidShape(format!(
            "PLE f32 output len {} != expected {need}",
            dst_f32.len()
        )));
    }
    for r in 0..rows {
        let row = pod_read_unaligned::<PleInt4Row>(
            &src_bytes[r * PLE_INT4_ROW_BYTES..(r + 1) * PLE_INT4_ROW_BYTES],
        );
        let dst_row: &mut [f32; PLE_ROW_BYTES] = (&mut dst_f32
            [r * PLE_ROW_BYTES..(r + 1) * PLE_ROW_BYTES])
            .try_into()
            .map_err(|_| QuantError::InvalidShape("PLE f32 row slice mismatch".into()))?;
        decode_ple_row_int4(&row, dst_row);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleIoMode {
    Auto,
    Mmap,
    Pread,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleRowFormat {
    Fp8E4m3,
    MidTreadInt4,
    Bf16,
    F16,
    F32,
    Q8_0,
    Q4_0,
    Iq4Nl,
}

impl PleRowFormat {
    pub fn row_bytes(self, cols: usize) -> Result<usize, QuantError> {
        if cols == 0 {
            return Err(QuantError::InvalidShape("PLE cols must be > 0".into()));
        }
        match self {
            Self::Fp8E4m3 => Ok(cols),
            Self::MidTreadInt4 => {
                if cols != PLE_ROW_BYTES {
                    return Err(QuantError::InvalidShape(format!(
                        "MidTreadInt4 requires {PLE_ROW_BYTES} cols, got {cols}"
                    )));
                }
                Ok(PLE_INT4_ROW_BYTES)
            }
            Self::Bf16 | Self::F16 => Ok(cols * 2),
            Self::F32 => Ok(cols * 4),
            Self::Q8_0 => {
                if !cols.is_multiple_of(32) {
                    return Err(QuantError::InvalidShape(format!(
                        "Q8_0 PLE requires cols divisible by 32, got {cols}"
                    )));
                }
                Ok((cols / 32) * 34)
            }
            Self::Q4_0 | Self::Iq4Nl => {
                if !cols.is_multiple_of(32) {
                    return Err(QuantError::InvalidShape(format!(
                        "4-bit 32-elem PLE requires cols divisible by 32, got {cols}"
                    )));
                }
                Ok((cols / 32) * 18)
            }
        }
    }
}

enum PleBacking {
    Mmap(Mmap),
    #[cfg(unix)]
    Pread { file: File },
    #[cfg(not(unix))]
    Pread { file: std::sync::Mutex<File> },
}

const DEFAULT_PLE_CANDIDATES: &[&str] = &[
    "per_layer_token_embd.weight",
    "blk.1.per_layer_token_embd.weight",
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
    "ple_embedding.weight",
];

const PREAD_AUTO_THRESHOLD_BYTES: u64 = 256 << 20;

/// Lazy external shard reader for `per_layer_token_embd.weight` via `mmap` or `pread`,
/// parsing only checkpoint headers on open and reading touched rows on demand.
pub struct ExternalPleReader {
    tensor_name: String,
    backing: PleBacking,
    effective_mode: PleIoMode,
    data_offset: u64,
    num_rows: u64,
    cols: usize,
    row_bytes: usize,
    format: PleRowFormat,
    params: Option<PleParams>,
}

impl ExternalPleReader {
    pub fn open_gguf(path: impl AsRef<Path>, io_mode: PleIoMode) -> Result<Self, QuantError> {
        Self::open_gguf_internal(path.as_ref(), None, io_mode)
    }

    pub fn open_gguf_tensor(
        path: impl AsRef<Path>,
        tensor_name: &str,
        io_mode: PleIoMode,
    ) -> Result<Self, QuantError> {
        Self::open_gguf_internal(path.as_ref(), Some(tensor_name), io_mode)
    }

    fn open_gguf_internal(
        path: &Path,
        explicit_name: Option<&str>,
        io_mode: PleIoMode,
    ) -> Result<Self, QuantError> {
        let first_scan = scan_gguf_header(path, explicit_name)?;
        let mut ple_kv = first_scan.ple_kv;
        if let Some(found) = first_scan.found {
            let mut reader = Self::open_raw_with_name(
                path,
                found.name,
                found.offset,
                found.num_rows,
                found.cols,
                found.format,
                io_mode,
            )?;
            if let Some(params) = ple_kv.into_params(reader.num_rows()) {
                reader.set_params(params);
            }
            return Ok(reader);
        }
        if first_scan.split_count > 1 {
            let split_paths = discover_gguf_split_paths(path, first_scan.split_count)?;
            for shard_path in split_paths.into_iter().skip(1) {
                let scan = scan_gguf_header(&shard_path, explicit_name)?;
                ple_kv.merge_missing(&scan.ple_kv);
                if let Some(found) = scan.found {
                    let mut reader = Self::open_raw_with_name(
                        &shard_path,
                        found.name,
                        found.offset,
                        found.num_rows,
                        found.cols,
                        found.format,
                        io_mode,
                    )?;
                    if let Some(params) = ple_kv.into_params(reader.num_rows()) {
                        reader.set_params(params);
                    }
                    return Ok(reader);
                }
            }
        }
        Err(QuantError::MissingTensor(
            explicit_name
                .unwrap_or("per_layer_token_embd.weight")
                .to_string(),
        ))
    }

    pub fn open_safetensors(
        path: impl AsRef<Path>,
        tensor_name: Option<&str>,
        io_mode: PleIoMode,
    ) -> Result<Self, QuantError> {
        let path = path.as_ref();
        let ar = SafetensorsArchive::open(path)?;
        let meta = if let Some(name) = tensor_name {
            ar.tensor_meta(name)
                .ok_or_else(|| QuantError::MissingTensor(name.to_string()))?
        } else {
            DEFAULT_PLE_CANDIDATES
                .iter()
                .find_map(|cand| ar.tensor_meta(cand))
                .ok_or_else(|| {
                    QuantError::MissingTensor("per_layer_token_embd.weight".to_string())
                })?
        };
        if meta.shape.len() != 2 || meta.shape[0] == 0 || meta.shape[1] == 0 {
            return Err(QuantError::InvalidShape(format!(
                "PLE tensor {} expected 2D shape, got {:?}",
                meta.name, meta.shape
            )));
        }
        let format = match meta.dtype {
            Some(DType::F8E4m3) => PleRowFormat::Fp8E4m3,
            Some(DType::Bf16) => PleRowFormat::Bf16,
            Some(DType::F16) => PleRowFormat::F16,
            Some(DType::F32) => PleRowFormat::F32,
            other => {
                return Err(QuantError::InvalidDType(format!(
                    "unsupported PLE safetensors dtype {other:?}"
                )));
            }
        };
        let shard_path = ar.shard_path(meta.range.file_index).unwrap_or(path);
        let cols = usize::try_from(meta.shape[1])
            .map_err(|_| QuantError::OutOfBounds("PLE cols overflow".into()))?;
        Self::open_raw_with_name(
            shard_path,
            meta.name.clone(),
            meta.range.offset,
            meta.shape[0],
            cols,
            format,
            io_mode,
        )
    }

    pub fn open_raw(
        path: impl AsRef<Path>,
        offset: u64,
        num_rows: u64,
        cols: usize,
        format: PleRowFormat,
        io_mode: PleIoMode,
    ) -> Result<Self, QuantError> {
        Self::open_raw_with_name(
            path.as_ref(),
            "per_layer_token_embd.weight".to_string(),
            offset,
            num_rows,
            cols,
            format,
            io_mode,
        )
    }

    fn open_raw_with_name(
        path: &Path,
        tensor_name: String,
        offset: u64,
        num_rows: u64,
        cols: usize,
        format: PleRowFormat,
        io_mode: PleIoMode,
    ) -> Result<Self, QuantError> {
        if num_rows == 0 {
            return Err(QuantError::InvalidShape("PLE num_rows must be > 0".into()));
        }
        let row_bytes = format.row_bytes(cols)?;
        let table_bytes = num_rows
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| QuantError::OutOfBounds("PLE table bytes overflow".into()))?;
        let end = offset
            .checked_add(table_bytes)
            .ok_or_else(|| QuantError::OutOfBounds("PLE file range overflow".into()))?;
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if end > file_len {
            return Err(QuantError::OutOfBounds(format!(
                "PLE tensor {tensor_name} range [{offset}, {end}) exceeds file len {file_len}"
            )));
        }

        let effective_mode = match io_mode {
            PleIoMode::Mmap => PleIoMode::Mmap,
            PleIoMode::Pread => PleIoMode::Pread,
            PleIoMode::Auto => {
                if file_len >= PREAD_AUTO_THRESHOLD_BYTES {
                    PleIoMode::Pread
                } else {
                    PleIoMode::Mmap
                }
            }
        };

        let backing = match effective_mode {
            PleIoMode::Mmap => {
                // SAFETY: file is opened read-only and stays immutable for reader lifetime.
                let mmap = unsafe { Mmap::map(&file)? };
                PleBacking::Mmap(mmap)
            }
            PleIoMode::Pread => {
                #[cfg(unix)]
                {
                    PleBacking::Pread { file }
                }
                #[cfg(not(unix))]
                {
                    PleBacking::Pread {
                        file: std::sync::Mutex::new(file),
                    }
                }
            }
            PleIoMode::Auto => unreachable!(),
        };

        Ok(Self {
            tensor_name,
            backing,
            effective_mode,
            data_offset: offset,
            num_rows,
            cols,
            row_bytes,
            format,
            params: None,
        })
    }

    pub fn tensor_name(&self) -> &str {
        &self.tensor_name
    }

    pub const fn num_rows(&self) -> u64 {
        self.num_rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }

    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub const fn format(&self) -> PleRowFormat {
        self.format
    }

    pub const fn io_mode(&self) -> PleIoMode {
        self.effective_mode
    }

    pub const fn params(&self) -> Option<&PleParams> {
        self.params.as_ref()
    }

    pub fn set_params(&mut self, params: PleParams) {
        self.params = Some(params);
    }

    pub const fn table_bytes(&self) -> u64 {
        self.num_rows * self.row_bytes as u64
    }

    pub fn read_row_raw(&self, row_idx: u64, dst: &mut [u8]) -> Result<(), QuantError> {
        if row_idx >= self.num_rows {
            return Err(QuantError::OutOfBounds(format!(
                "PLE row {row_idx} >= num_rows {}",
                self.num_rows
            )));
        }
        if dst.len() < self.row_bytes {
            return Err(QuantError::InvalidShape(format!(
                "PLE row buffer {} < {}",
                dst.len(),
                self.row_bytes
            )));
        }
        let off = self
            .data_offset
            .checked_add(row_idx * self.row_bytes as u64)
            .ok_or_else(|| QuantError::OutOfBounds("PLE row offset overflow".into()))?;
        let out = &mut dst[..self.row_bytes];
        match &self.backing {
            PleBacking::Mmap(mmap) => {
                let start = usize::try_from(off)
                    .map_err(|_| QuantError::OutOfBounds("PLE mmap offset overflow".into()))?;
                out.copy_from_slice(&mmap[start..start + self.row_bytes]);
                Ok(())
            }
            #[cfg(unix)]
            PleBacking::Pread { file } => {
                use std::os::unix::fs::FileExt;
                let mut pos = 0usize;
                while pos < out.len() {
                    let n = file.read_at(&mut out[pos..], off + pos as u64)?;
                    if n == 0 {
                        return Err(QuantError::OutOfBounds(
                            "unexpected EOF reading PLE row via pread".into(),
                        ));
                    }
                    pos += n;
                }
                Ok(())
            }
            #[cfg(not(unix))]
            PleBacking::Pread { file } => {
                let mut f = file
                    .lock()
                    .map_err(|_| QuantError::CodecError("PLE pread file mutex poisoned".into()))?;
                f.seek(SeekFrom::Start(off))?;
                f.read_exact(out)?;
                Ok(())
            }
        }
    }

    pub fn read_rows_raw(&self, row_ids: &[u64], dst: &mut [u8]) -> Result<(), QuantError> {
        let need = row_ids.len() * self.row_bytes;
        if dst.len() < need {
            return Err(QuantError::InvalidShape(format!(
                "PLE raw output len {} < {need}",
                dst.len()
            )));
        }
        for (i, &r) in row_ids.iter().enumerate() {
            let slot = &mut dst[i * self.row_bytes..(i + 1) * self.row_bytes];
            self.read_row_raw(r, slot)?;
        }
        Ok(())
    }

    pub fn read_rows_f32(
        &self,
        row_ids: &[u64],
        weight_scale: f32,
        dst: &mut [f32],
    ) -> Result<(), QuantError> {
        let need = row_ids.len() * self.cols;
        if dst.len() < need {
            return Err(QuantError::InvalidShape(format!(
                "PLE f32 output len {} < {need}",
                dst.len()
            )));
        }
        let mut raw = vec![0u8; self.row_bytes];
        for (i, &r) in row_ids.iter().enumerate() {
            self.read_row_raw(r, &mut raw)?;
            decode_ple_raw_row(
                self.format,
                self.cols,
                &raw,
                weight_scale,
                &mut dst[i * self.cols..(i + 1) * self.cols],
            )?;
        }
        Ok(())
    }

    pub fn read_rows_int4(
        &self,
        row_ids: &[u64],
        weight_scale: f32,
        dst_bytes: &mut [u8],
    ) -> Result<(), QuantError> {
        if self.cols != PLE_ROW_BYTES {
            return Err(QuantError::InvalidShape(format!(
                "PLE INT4 requires {} cols, got {}",
                PLE_ROW_BYTES, self.cols
            )));
        }
        let need = row_ids.len() * PLE_INT4_ROW_BYTES;
        if dst_bytes.len() < need {
            return Err(QuantError::InvalidShape(format!(
                "PLE INT4 output len {} < {need}",
                dst_bytes.len()
            )));
        }
        if self.format == PleRowFormat::MidTreadInt4 {
            return self.read_rows_raw(row_ids, &mut dst_bytes[..need]);
        }
        let mut raw = vec![0u8; self.row_bytes];
        let mut f32_row = [0.0f32; PLE_ROW_BYTES];
        for (i, &r) in row_ids.iter().enumerate() {
            self.read_row_raw(r, &mut raw)?;
            decode_ple_raw_row(self.format, self.cols, &raw, weight_scale, &mut f32_row)?;
            let encoded = encode_ple_row_int4(&f32_row);
            let slot = &mut dst_bytes[i * PLE_INT4_ROW_BYTES..(i + 1) * PLE_INT4_ROW_BYTES];
            slot.copy_from_slice(bytemuck::bytes_of(&encoded));
        }
        Ok(())
    }

    pub fn gather_tokens_f32(
        &self,
        tokens: &[i32],
        history: NgramHistory,
        row_ids_scratch: &mut [u64],
        out_f32: &mut [f32],
    ) -> Result<NgramHistory, QuantError> {
        let params = self
            .params
            .as_ref()
            .ok_or_else(|| QuantError::CodecError("ExternalPleReader missing PleParams".into()))?;
        let need_rows = tokens.len() * PLE_NGRAM_HEADS;
        params.compute_row_ids(tokens, history, row_ids_scratch)?;
        self.read_rows_f32(
            &row_ids_scratch[..need_rows],
            params.weight_scale,
            out_f32,
        )?;
        Ok(history.advance(tokens, params.eos))
    }

    pub fn gather_tokens_int4(
        &self,
        tokens: &[i32],
        history: NgramHistory,
        row_ids_scratch: &mut [u64],
        out_int4_bytes: &mut [u8],
    ) -> Result<NgramHistory, QuantError> {
        let params = self
            .params
            .as_ref()
            .ok_or_else(|| QuantError::CodecError("ExternalPleReader missing PleParams".into()))?;
        let need_rows = tokens.len() * PLE_NGRAM_HEADS;
        params.compute_row_ids(tokens, history, row_ids_scratch)?;
        self.read_rows_int4(
            &row_ids_scratch[..need_rows],
            params.weight_scale,
            out_int4_bytes,
        )?;
        Ok(history.advance(tokens, params.eos))
    }
}

fn decode_ple_raw_row(
    format: PleRowFormat,
    cols: usize,
    raw: &[u8],
    weight_scale: f32,
    out: &mut [f32],
) -> Result<(), QuantError> {
    match format {
        PleRowFormat::Fp8E4m3 => {
            for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                *dst = e4m3fn_to_f32(b) * weight_scale;
            }
        }
        PleRowFormat::MidTreadInt4 => {
            let row = pod_read_unaligned::<PleInt4Row>(raw);
            let dst_arr: &mut [f32; PLE_ROW_BYTES] = out
                .try_into()
                .map_err(|_| QuantError::InvalidShape("PLE INT4 decode col mismatch".into()))?;
            decode_ple_row_int4(&row, dst_arr);
        }
        PleRowFormat::Bf16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                *dst = bf16::from_bits(bits).to_f32();
            }
        }
        PleRowFormat::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                *dst = f16::from_bits(bits).to_f32();
            }
        }
        PleRowFormat::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bytes = [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]];
                *dst = f32::from_le_bytes(bytes);
            }
        }
        PleRowFormat::Q8_0 => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let blk = pod_read_unaligned::<BlockQ8_0>(&raw[b * 34..(b + 1) * 34]);
                blk.dequantize_block(&mut out[b * 32..(b + 1) * 32])?;
            }
        }
        PleRowFormat::Q4_0 => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let blk = pod_read_unaligned::<BlockQ4_0>(&raw[b * 18..(b + 1) * 18]);
                blk.dequantize_block(&mut out[b * 32..(b + 1) * 32])?;
            }
        }
        PleRowFormat::Iq4Nl => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let blk = pod_read_unaligned::<BlockIq4Nl>(&raw[b * 18..(b + 1) * 18]);
                blk.dequantize_block(&mut out[b * 32..(b + 1) * 32])?;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct GgufPleKvMeta {
    multipliers: Option<[i64; 3]>,
    head_offsets: Option<[i64; PLE_NGRAM_HEADS]>,
    head_sizes: Option<[i64; PLE_NGRAM_HEADS]>,
    eos: Option<i32>,
    tokenizer_eos: Option<i32>,
}

impl GgufPleKvMeta {
    fn merge_missing(&mut self, other: &Self) {
        self.multipliers = self.multipliers.or(other.multipliers);
        self.head_offsets = self.head_offsets.or(other.head_offsets);
        self.head_sizes = self.head_sizes.or(other.head_sizes);
        self.eos = self.eos.or(other.eos);
        self.tokenizer_eos = self.tokenizer_eos.or(other.tokenizer_eos);
    }

    fn into_params(self, total_rows: u64) -> Option<PleParams> {
        let multipliers = self.multipliers?;
        let head_offsets = self.head_offsets?;
        let head_sizes = self.head_sizes?;
        Some(PleParams {
            multipliers,
            head_sizes,
            head_offsets,
            weight_scale: 1.0,
            shard_rows: (total_rows / PLE_SHARDS as u64).max(1),
            total_rows,
            eos: self.eos.or(self.tokenizer_eos).unwrap_or(248_044),
        })
    }
}

struct GgufFoundTensor {
    name: String,
    offset: u64,
    num_rows: u64,
    cols: usize,
    format: PleRowFormat,
}

struct GgufHeaderScan {
    split_count: usize,
    ple_kv: GgufPleKvMeta,
    found: Option<GgufFoundTensor>,
}

fn gguf_read_u32(r: &mut impl Read) -> Result<u32, QuantError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn gguf_read_u64(r: &mut impl Read) -> Result<u64, QuantError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn gguf_read_string(r: &mut impl Read) -> Result<String, QuantError> {
    let len_u64 = gguf_read_u64(r)?;
    if len_u64 > MAX_STRING {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf string len {len_u64} > MAX_STRING {MAX_STRING}"
        )));
    }
    let len = usize::try_from(len_u64)
        .map_err(|_| QuantError::SecurityCapExceeded("gguf string len overflow".into()))?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| QuantError::InvalidHeader(format!("invalid UTF-8 in GGUF string: {e}")))
}

fn gguf_skip_string(r: &mut (impl Read + Seek)) -> Result<(), QuantError> {
    let len_u64 = gguf_read_u64(r)?;
    if len_u64 > MAX_STRING {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf string len {len_u64} > MAX_STRING {MAX_STRING}"
        )));
    }
    let len = i64::try_from(len_u64)
        .map_err(|_| QuantError::SecurityCapExceeded("gguf string skip overflow".into()))?;
    r.seek(SeekFrom::Current(len))?;
    Ok(())
}

fn gguf_skip_or_read_kv(
    r: &mut (impl Read + Seek),
    ty: u32,
    depth: usize,
    want_u32: bool,
) -> Result<Option<u32>, QuantError> {
    match ty {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(want_u32.then_some(b[0] as u32))
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            let v = (b[0] as i8) as i32;
            Ok((want_u32 && v >= 0).then_some(v as u32))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(want_u32.then_some(u16::from_le_bytes(b) as u32))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            let v = i16::from_le_bytes(b) as i32;
            Ok((want_u32 && v >= 0).then_some(v as u32))
        }
        4 => {
            let v = gguf_read_u32(r)?;
            Ok(want_u32.then_some(v))
        }
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            let v = i32::from_le_bytes(b);
            Ok((want_u32 && v >= 0).then_some(v as u32))
        }
        6 => {
            r.seek(SeekFrom::Current(4))?;
            Ok(None)
        }
        7 => {
            r.seek(SeekFrom::Current(1))?;
            Ok(None)
        }
        8 => {
            gguf_skip_string(r)?;
            Ok(None)
        }
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(QuantError::SecurityCapExceeded(format!(
                    "gguf array depth >= {MAX_ARRAY_DEPTH}"
                )));
            }
            let elem_ty = gguf_read_u32(r)?;
            let count = gguf_read_u64(r)?;
            if count > MAX_ARRAY {
                return Err(QuantError::SecurityCapExceeded(format!(
                    "gguf array count {count} > MAX_ARRAY {MAX_ARRAY}"
                )));
            }
            let fixed_elem_bytes: Option<i64> = match elem_ty {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            };
            if let Some(stride) = fixed_elem_bytes {
                let skip = i64::try_from(count)
                    .ok()
                    .and_then(|c| c.checked_mul(stride))
                    .ok_or_else(|| QuantError::OutOfBounds("gguf array skip overflow".into()))?;
                r.seek(SeekFrom::Current(skip))?;
            } else {
                for _ in 0..count {
                    gguf_skip_or_read_kv(r, elem_ty, depth + 1, false)?;
                }
            }
            Ok(None)
        }
        10 => {
            let v = gguf_read_u64(r)?;
            Ok(want_u32.then(|| u32::try_from(v).ok()).flatten())
        }
        11 | 12 => {
            r.seek(SeekFrom::Current(8))?;
            Ok(None)
        }
        other => Err(QuantError::InvalidHeader(format!(
            "unknown GGUF KV type {other}"
        ))),
    }
}

fn gguf_read_int_elem(r: &mut impl Read, elem_ty: u32) -> Result<Option<i64>, QuantError> {
    match elem_ty {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some(b[0] as i64))
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some((b[0] as i8) as i64))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(u16::from_le_bytes(b) as i64))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(i16::from_le_bytes(b) as i64))
        }
        4 => Ok(Some(gguf_read_u32(r)? as i64)),
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(Some(i32::from_le_bytes(b) as i64))
        }
        10 => {
            let v = gguf_read_u64(r)?;
            Ok(i64::try_from(v).ok())
        }
        11 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(Some(i64::from_le_bytes(b)))
        }
        _ => Ok(None),
    }
}

fn gguf_read_i64_array(r: &mut (impl Read + Seek), expected_len: usize) -> Result<Option<Vec<i64>>, QuantError> {
    let elem_ty = gguf_read_u32(r)?;
    let count = gguf_read_u64(r)?;
    if count > MAX_ARRAY {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf array count {count} > MAX_ARRAY {MAX_ARRAY}"
        )));
    }
    let is_int = matches!(elem_ty, 0..=5 | 10 | 11);
    if is_int && count as usize == expected_len {
        let mut out = Vec::with_capacity(expected_len);
        let mut valid = true;
        for _ in 0..expected_len {
            match gguf_read_int_elem(r, elem_ty)? {
                Some(v) => out.push(v),
                None => valid = false,
            }
        }
        return Ok(valid.then_some(out));
    }
    let fixed_elem_bytes: Option<i64> = match elem_ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    if let Some(stride) = fixed_elem_bytes {
        let skip = i64::try_from(count)
            .ok()
            .and_then(|c| c.checked_mul(stride))
            .ok_or_else(|| QuantError::OutOfBounds("gguf array skip overflow".into()))?;
        r.seek(SeekFrom::Current(skip))?;
    } else {
        for _ in 0..count {
            gguf_skip_or_read_kv(r, elem_ty, 1, false)?;
        }
    }
    Ok(None)
}

fn ggml_to_ple_format(ty: GgmlType) -> Result<PleRowFormat, QuantError> {
    match ty {
        GgmlType::F32 => Ok(PleRowFormat::F32),
        GgmlType::F16 => Ok(PleRowFormat::F16),
        GgmlType::BF16 => Ok(PleRowFormat::Bf16),
        GgmlType::Q8_0 => Ok(PleRowFormat::Q8_0),
        GgmlType::Q4_0 => Ok(PleRowFormat::Q4_0),
        GgmlType::IQ4_NL => Ok(PleRowFormat::Iq4Nl),
        other => Err(QuantError::UnsupportedFormat(format!(
            "unsupported GGUF PLE tensor type {other:?}"
        ))),
    }
}

fn scan_gguf_header(path: &Path, explicit_name: Option<&str>) -> Result<GgufHeaderScan, QuantError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut r = BufReader::new(file);

    let magic = gguf_read_u32(&mut r)?;
    if magic != GGUF_MAGIC {
        return Err(QuantError::InvalidHeader(format!(
            "bad GGUF magic 0x{magic:08x}"
        )));
    }
    let version = gguf_read_u32(&mut r)?;
    if version != 2 && version != 3 {
        return Err(QuantError::InvalidHeader(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count = gguf_read_u64(&mut r)?;
    if tensor_count > MAX_TENSORS {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf tensor_count {tensor_count} > MAX_TENSORS {MAX_TENSORS}"
        )));
    }
    let kv_count = gguf_read_u64(&mut r)?;
    if kv_count > MAX_KV {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf kv_count {kv_count} > MAX_KV {MAX_KV}"
        )));
    }

    let mut alignment = DEFAULT_GGUF_ALIGNMENT as u64;
    let mut split_count = 1usize;
    let mut ple_kv = GgufPleKvMeta::default();
    for _ in 0..kv_count {
        let key = gguf_read_string(&mut r)?;
        let ty = gguf_read_u32(&mut r)?;
        if ty == 9 && key.ends_with(".ple.layer_multipliers") {
            if let Some(vals) = gguf_read_i64_array(&mut r, 3)? {
                ple_kv.multipliers = Some([vals[0], vals[1], vals[2]]);
            }
            continue;
        }
        if ty == 9 && key.ends_with(".ple.head_offsets") {
            if let Some(vals) = gguf_read_i64_array(&mut r, PLE_NGRAM_HEADS)?
                && let Ok(arr) = vals.try_into()
            {
                ple_kv.head_offsets = Some(arr);
            }
            continue;
        }
        if ty == 9 && key.ends_with(".ple.head_vocab_sizes") {
            if let Some(vals) = gguf_read_i64_array(&mut r, PLE_NGRAM_HEADS)?
                && let Ok(arr) = vals.try_into()
            {
                ple_kv.head_sizes = Some(arr);
            }
            continue;
        }
        let want_eos = key.ends_with(".ple.eos_token_id");
        let want_tok_eos = key == "tokenizer.ggml.eos_token_id";
        let want = key == "general.alignment" || key == "split.count" || want_eos || want_tok_eos;
        let val = gguf_skip_or_read_kv(&mut r, ty, 0, want)?;
        if key == "general.alignment"
            && let Some(a) = val
        {
            alignment = a as u64;
        } else if key == "split.count"
            && let Some(sc) = val
        {
            split_count = sc as usize;
        } else if want_eos
            && let Some(eos) = val.and_then(|v| i32::try_from(v).ok())
        {
            ple_kv.eos = Some(eos);
        } else if want_tok_eos
            && let Some(eos) = val.and_then(|v| i32::try_from(v).ok())
        {
            ple_kv.tokenizer_eos = Some(eos);
        }
    }
    if alignment == 0 || !alignment.is_power_of_two() || alignment > (1 << 20) {
        return Err(QuantError::InvalidHeader(format!(
            "invalid gguf alignment {alignment}"
        )));
    }
    if split_count == 0 || split_count > MAX_SPLITS {
        return Err(QuantError::SecurityCapExceeded(format!(
            "gguf split.count {split_count} outside 1..={MAX_SPLITS}"
        )));
    }

    struct Pending {
        name: String,
        shape: Vec<u64>,
        ggml_type: GgmlType,
        rel_offset: u64,
        byte_len: u64,
    }
    let mut best_rank: Option<(usize, Pending)> = None;
    for _ in 0..tensor_count {
        let name = gguf_read_string(&mut r)?;
        let n_dims = gguf_read_u32(&mut r)?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(QuantError::SecurityCapExceeded(format!(
                "tensor {name} n_dims {n_dims} outside 1..={MAX_DIMS}"
            )));
        }
        let mut shape = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            shape.push(gguf_read_u64(&mut r)?);
        }
        let ggml_raw = gguf_read_u32(&mut r)?;
        let ggml_type = GgmlType::from_u32(ggml_raw)?;
        let rel_offset = gguf_read_u64(&mut r)?;
        let byte_len = ggml_type.byte_len(&shape)?;

        let rank = if let Some(target) = explicit_name {
            (name == target).then_some(0)
        } else {
            DEFAULT_PLE_CANDIDATES.iter().position(|&c| c == name)
        };
        if let Some(rk) = rank {
            let replace = best_rank.as_ref().is_none_or(|(prev, _)| rk < *prev);
            if replace {
                best_rank = Some((
                    rk,
                    Pending {
                        name,
                        shape,
                        ggml_type,
                        rel_offset,
                        byte_len,
                    },
                ));
            }
        }
    }

    let hdr_end = r.stream_position()?;
    let mask = alignment - 1;
    let data_start = hdr_end
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| QuantError::OutOfBounds("gguf header alignment overflow".into()))?;
    if data_start > file_len {
        return Err(QuantError::OutOfBounds(format!(
            "gguf data_start {data_start} > file_len {file_len}"
        )));
    }

    let found = if let Some((_, p)) = best_rank {
        if p.shape.len() < 2 {
            return Err(QuantError::InvalidShape(format!(
                "GGUF PLE tensor {} expected >= 2 dims, got {:?}",
                p.name, p.shape
            )));
        }
        let cols = usize::try_from(p.shape[0])
            .map_err(|_| QuantError::OutOfBounds("PLE cols overflow".into()))?;
        let mut num_rows = 1u64;
        for &d in &p.shape[1..] {
            num_rows = num_rows
                .checked_mul(d)
                .ok_or_else(|| QuantError::OutOfBounds("PLE num_rows overflow".into()))?;
        }
        let abs_offset = data_start
            .checked_add(p.rel_offset)
            .ok_or_else(|| QuantError::OutOfBounds("GGUF PLE offset overflow".into()))?;
        let abs_end = abs_offset
            .checked_add(p.byte_len)
            .ok_or_else(|| QuantError::OutOfBounds("GGUF PLE end overflow".into()))?;
        if abs_end > file_len {
            return Err(QuantError::OutOfBounds(format!(
                "GGUF PLE tensor {} range [{abs_offset}, {abs_end}) exceeds file_len {file_len}",
                p.name
            )));
        }
        Some(GgufFoundTensor {
            name: p.name,
            offset: abs_offset,
            num_rows,
            cols,
            format: ggml_to_ple_format(p.ggml_type)?,
        })
    } else {
        None
    };

    Ok(GgufHeaderScan {
        split_count,
        ple_kv,
        found,
    })
}

fn discover_gguf_split_paths(first_path: &Path, split_count: usize) -> Result<Vec<PathBuf>, QuantError> {
    let fname = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| QuantError::InvalidHeader("invalid GGUF split filename".into()))?;
    let suffix = format!("-00001-of-{split_count:05}.gguf");
    let prefix = fname.strip_suffix(&suffix).ok_or_else(|| {
        QuantError::InvalidHeader(format!(
            "split GGUF file {fname} does not match expected *{suffix} naming"
        ))
    })?;
    let dir = first_path.parent().unwrap_or_else(|| Path::new("."));
    let mut paths = Vec::with_capacity(split_count);
    for idx in 1..=split_count {
        let candidate = dir.join(format!("{prefix}-{idx:05}-of-{split_count:05}.gguf"));
        if !candidate.is_file() {
            return Err(QuantError::InvalidHeader(format!(
                "missing GGUF split shard {}",
                candidate.display()
            )));
        }
        paths.push(candidate);
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::quantize_row_q8_0;
    use crate::checkpoint::{write_gguf_file, write_safetensors_file};
    use danlu_ir::model::GgufMetaValue;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn quantize_test_q4_0(src: &[f32]) -> Vec<BlockQ4_0> {
        let (chunks, _) = src.as_chunks::<32>();
        chunks
            .iter()
            .map(|blk| {
                let mut amax = 0.0f32;
                let mut max_val = 0.0f32;
                for &v in blk {
                    if v.abs() > amax {
                        amax = v.abs();
                        max_val = v;
                    }
                }
                let d_f32 = max_val / -8.0;
                let d_f16 = f16::from_f32(d_f32);
                let d = d_f16.to_f32();
                let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
                let mut qs = [0u8; 16];
                for j in 0..16 {
                    let q0 = ((blk[j] * inv_d + 8.5) as i32).clamp(0, 15) as u8;
                    let q1 = ((blk[j + 16] * inv_d + 8.5) as i32).clamp(0, 15) as u8;
                    qs[j] = q0 | (q1 << 4);
                }
                BlockQ4_0 {
                    d: d_f16.to_bits(),
                    qs,
                }
            })
            .collect()
    }

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(tag: &str) -> Self {
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "danlu_ple_test_{tag}_{}_{}",
                std::process::id(),
                ns
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path); // ignore: best-effort test temp dir cleanup
        }
    }

    #[test]
    fn ple_mid_tread_int4_codec_parity_and_shrinkage() {
        const _: () = assert!(PLE_INT4_ROW_BYTES == 72 && PLE_ROW_BYTES == 128);
        assert!((PLE_INT4_SHRINKAGE_RATIO - (128.0 / 72.0)).abs() < 1e-12);
        assert!(std::hint::black_box(PLE_INT4_SHRINKAGE_RATIO) > 1.77);

        let mut src = [0.0f32; PLE_ROW_BYTES];
        for (i, v) in src.iter_mut().enumerate() {
            if i % 7 == 0 {
                *v = 0.0;
            } else {
                *v = ((i as f32) - 63.5) * 0.03125;
            }
        }

        let row = encode_ple_row_int4(&src);
        let mut decoded = [0.0f32; PLE_ROW_BYTES];
        decode_ple_row_int4(&row, &mut decoded);

        let mut max_err = 0.0f32;
        for (i, (&orig, &rec)) in src.iter().zip(decoded.iter()).enumerate() {
            if orig == 0.0 {
                assert_eq!(rec, 0.0, "mid-tread zero must decode identically at {i}");
            }
            max_err = max_err.max((orig - rec).abs());
        }
        assert!(max_err < 0.2, "unexpected mid-tread INT4 max error {max_err}");

        // Symmetric negation preserves exact magnitude reconstruction.
        let mut neg = [0.0f32; PLE_ROW_BYTES];
        for (d, &s) in neg.iter_mut().zip(src.iter()) {
            *d = -s;
        }
        let neg_row = encode_ple_row_int4(&neg);
        assert_eq!(neg_row.scales, row.scales);
        let mut neg_dec = [0.0f32; PLE_ROW_BYTES];
        decode_ple_row_int4(&neg_row, &mut neg_dec);
        for (a, b) in decoded.iter().zip(neg_dec.iter()) {
            assert!((a + b).abs() < 1e-6);
        }

        // Batch encode/decode roundtrip parity.
        let mut packed = vec![0u8; PLE_INT4_ROW_BYTES * 2];
        let two_rows: Vec<f32> = src.iter().chain(neg.iter()).copied().collect();
        encode_ple_rows_int4(&two_rows, &mut packed).unwrap();
        let mut unpacked = vec![0.0f32; PLE_ROW_BYTES * 2];
        decode_ple_rows_int4(&packed, &mut unpacked).unwrap();
        assert_eq!(&unpacked[..PLE_ROW_BYTES], &decoded[..]);
        assert_eq!(&unpacked[PLE_ROW_BYTES..], &neg_dec[..]);

        // FP8 -> INT4 -> BF16 parity against direct FP8 decode.
        let fp8_row: [u8; PLE_ROW_BYTES] = std::array::from_fn(|i| {
            f32_to_e4m3fn(((i as f32) - 64.0) * 0.125)
        });
        let int4_from_fp8 = encode_ple_row_int4_from_fp8(&fp8_row, 0.05);
        let mut bf16_out = [0u16; PLE_ROW_BYTES];
        decode_ple_row_int4_to_bf16(&int4_from_fp8, &mut bf16_out);
        for (i, &bits) in bf16_out.iter().enumerate() {
            let ref_val = e4m3fn_to_f32(fp8_row[i]) * 0.05;
            let got_val = bf16::from_bits(bits).to_f32();
            assert!((ref_val - got_val).abs() < 0.08, "idx {i}: {ref_val} vs {got_val}");
        }
    }

    #[test]
    fn external_ple_reader_gguf_mmap_vs_pread_parity() {
        let dir = TestDir::new("gguf_parity");
        let gguf_path = dir.path.join("qwen4exp-ple.gguf");

        let num_rows = 64usize;
        let mut f32_table = vec![0.0f32; num_rows * PLE_ROW_BYTES];
        for r in 0..num_rows {
            for c in 0..PLE_ROW_BYTES {
                f32_table[r * PLE_ROW_BYTES + c] =
                    (((r * 13 + c * 5) % 97) as f32 - 48.0) * 0.02;
            }
        }
        let q8_blocks = quantize_row_q8_0(&f32_table).unwrap();
        let q8_bytes = bytemuck::cast_slice(&q8_blocks);
        let q4_blocks = quantize_test_q4_0(&f32_table);
        let q4_bytes = bytemuck::cast_slice(&q4_blocks);

        let kv = vec![(
            "general.architecture",
            GgufMetaValue::String("qwen4exp".into()),
        )];
        let shape = [PLE_ROW_BYTES as u64, num_rows as u64];
        write_gguf_file(
            &gguf_path,
            &kv,
            &[
                ("per_layer_token_embd.weight", GgmlType::Q8_0, &shape, q8_bytes),
                ("blk.1.per_layer_token_embd.weight", GgmlType::Q4_0, &shape, q4_bytes),
            ],
        )
        .unwrap();

        let mmap_reader = ExternalPleReader::open_gguf(&gguf_path, PleIoMode::Mmap).unwrap();
        let pread_reader = ExternalPleReader::open_gguf(&gguf_path, PleIoMode::Pread).unwrap();
        assert_eq!(mmap_reader.tensor_name(), "per_layer_token_embd.weight");
        assert_eq!(mmap_reader.io_mode(), PleIoMode::Mmap);
        assert_eq!(pread_reader.io_mode(), PleIoMode::Pread);
        assert_eq!(mmap_reader.num_rows(), num_rows as u64);
        assert_eq!(mmap_reader.cols(), PLE_ROW_BYTES);
        assert_eq!(mmap_reader.format(), PleRowFormat::Q8_0);

        let probe_rows = [0u64, 7, 19, 31, 63];
        let mut raw_mmap = vec![0u8; probe_rows.len() * mmap_reader.row_bytes()];
        let mut raw_pread = vec![0u8; probe_rows.len() * pread_reader.row_bytes()];
        mmap_reader.read_rows_raw(&probe_rows, &mut raw_mmap).unwrap();
        pread_reader.read_rows_raw(&probe_rows, &mut raw_pread).unwrap();
        assert_eq!(raw_mmap, raw_pread);

        let mut f32_mmap = vec![0.0f32; probe_rows.len() * PLE_ROW_BYTES];
        let mut f32_pread = vec![0.0f32; probe_rows.len() * PLE_ROW_BYTES];
        mmap_reader.read_rows_f32(&probe_rows, 1.0, &mut f32_mmap).unwrap();
        pread_reader.read_rows_f32(&probe_rows, 1.0, &mut f32_pread).unwrap();
        assert_eq!(f32_mmap, f32_pread);

        for (slot, &r) in probe_rows.iter().enumerate() {
            for c in 0..PLE_ROW_BYTES {
                let expected = f32_table[r as usize * PLE_ROW_BYTES + c];
                let got = f32_pread[slot * PLE_ROW_BYTES + c];
                assert!((expected - got).abs() < 0.03, "row {r} col {c}: {expected} vs {got}");
            }
        }

        // Also verify gather_tokens_f32 + gather_tokens_int4 parity with PleParams.
        let params = PleParams {
            multipliers: [1_000_003, 1_000_033, 1_000_037],
            head_sizes: [4; PLE_NGRAM_HEADS],
            head_offsets: std::array::from_fn(|h| (h as i64) * 4),
            weight_scale: 1.0,
            shard_rows: 4,
            total_rows: 64,
            eos: 2,
        };
        let mut q4_reader = ExternalPleReader::open_gguf_tensor(
            &gguf_path,
            "blk.1.per_layer_token_embd.weight",
            PleIoMode::Pread,
        )
        .unwrap();
        assert_eq!(q4_reader.format(), PleRowFormat::Q4_0);
        assert_eq!(q4_reader.row_bytes(), PLE_INT4_ROW_BYTES);
        q4_reader.set_params(params);

        let tokens = [11i32, 23, 37];
        let mut row_ids = vec![0u64; tokens.len() * PLE_NGRAM_HEADS];
        let mut gathered_f32 = vec![0.0f32; tokens.len() * PLE_NGRAM_HEADS * PLE_ROW_BYTES];
        let mut gathered_int4 = vec![0u8; tokens.len() * PLE_INT4_TOKEN_BYTES];
        let h1 = q4_reader
            .gather_tokens_f32(&tokens, NgramHistory::new(2), &mut row_ids, &mut gathered_f32)
            .unwrap();
        let h2 = q4_reader
            .gather_tokens_int4(&tokens, NgramHistory::new(2), &mut row_ids, &mut gathered_int4)
            .unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1, NgramHistory { prev1: 37, prev2: 23 });
    }

    #[test]
    fn external_ple_reader_split_gguf_and_safetensors_and_raw_int4() {
        let dir = TestDir::new("split_and_st");

        // 1. Split GGUF where per_layer_token_embd.weight resides in shard 2 of 2.
        let s1 = dir.path.join("model-00001-of-00002.gguf");
        let s2 = dir.path.join("model-00002-of-00002.gguf");
        let kv1 = vec![
            ("general.architecture", GgufMetaValue::String("qwen4exp".into())),
            ("split.count", GgufMetaValue::U32(2)),
        ];
        let dummy = vec![0u8; 64 * 4];
        write_gguf_file(&s1, &kv1, &[("token_embd.weight", GgmlType::F32, &[64, 1], &dummy)]).unwrap();

        let num_rows = 32usize;
        let mut ple_f16 = vec![0u8; num_rows * PLE_ROW_BYTES * 2];
        for r in 0..num_rows {
            for c in 0..PLE_ROW_BYTES {
                let val = ((r * 7 + c) as f32 - 40.0) * 0.05;
                let bits = f16::from_f32(val).to_le_bytes();
                let off = (r * PLE_ROW_BYTES + c) * 2;
                ple_f16[off..off + 2].copy_from_slice(&bits);
            }
        }
        write_gguf_file(
            &s2,
            &kv1,
            &[(
                "per_layer_token_embd.weight",
                GgmlType::F16,
                &[PLE_ROW_BYTES as u64, num_rows as u64],
                &ple_f16,
            )],
        )
        .unwrap();

        let split_reader = ExternalPleReader::open_gguf(&s1, PleIoMode::Pread).unwrap();
        assert_eq!(split_reader.format(), PleRowFormat::F16);
        let mut out_int4 = vec![0u8; 4 * PLE_INT4_ROW_BYTES];
        split_reader.read_rows_int4(&[0, 5, 17, 31], 1.0, &mut out_int4).unwrap();

        // 2. Safetensors external shard + raw INT4 external file parity.
        let st_path = dir.path.join("ple_ext.safetensors");
        let mut fp8_bytes = vec![0u8; num_rows * PLE_ROW_BYTES];
        for r in 0..num_rows {
            for c in 0..PLE_ROW_BYTES {
                fp8_bytes[r * PLE_ROW_BYTES + c] = f32_to_e4m3fn(((r + c) as f32 - 30.0) * 0.1);
            }
        }
        let st_shape = [num_rows as u64, PLE_ROW_BYTES as u64];
        write_safetensors_file(
            &st_path,
            &[("per_layer_token_embd.weight", DType::F8E4m3, &st_shape[..], &fp8_bytes)],
            None,
        )
        .unwrap();

        let st_mmap = ExternalPleReader::open_safetensors(&st_path, None, PleIoMode::Mmap).unwrap();
        let st_pread = ExternalPleReader::open_safetensors(&st_path, None, PleIoMode::Pread).unwrap();
        let all_ids: Vec<u64> = (0..num_rows as u64).collect();
        let mut st_int4 = vec![0u8; num_rows * PLE_INT4_ROW_BYTES];
        st_pread.read_rows_int4(&all_ids, 0.25, &mut st_int4).unwrap();

        let raw_int4_path = dir.path.join("ple_int4.bin");
        fs::write(&raw_int4_path, &st_int4).unwrap();
        let raw_reader = ExternalPleReader::open_raw(
            &raw_int4_path,
            0,
            num_rows as u64,
            PLE_ROW_BYTES,
            PleRowFormat::MidTreadInt4,
            PleIoMode::Pread,
        )
        .unwrap();

        let mut f32_from_st = vec![0.0f32; 3 * PLE_ROW_BYTES];
        let mut f32_from_raw = vec![0.0f32; 3 * PLE_ROW_BYTES];
        st_mmap.read_rows_f32(&[1, 14, 29], 0.25, &mut f32_from_st).unwrap();
        raw_reader.read_rows_f32(&[1, 14, 29], 0.25, &mut f32_from_raw).unwrap();
        let (st_subs, _) = f32_from_st.as_chunks::<PLE_INT4_SUBBLOCK_ELEMS>();
        let (raw_subs, _) = f32_from_raw.as_chunks::<PLE_INT4_SUBBLOCK_ELEMS>();
        for (sub_a, sub_b) in st_subs.iter().zip(raw_subs.iter()) {
            let sub_amax = sub_a.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let bound = 0.5 * (sub_amax / 7.0) + 0.01;
            for (&a, &b) in sub_a.iter().zip(sub_b.iter()) {
                assert!(
                    (a - b).abs() <= bound,
                    "FP8 vs MidTreadInt4 parity delta: {a} vs {b} (bound {bound})"
                );
            }
        }
    }

    #[test]
    fn external_ple_reader_iq4_nl_split_gguf_kv_params() {
        let dir = TestDir::new("iq4_nl_split");
        let s1 = dir.path.join("qwen4exp-00001-of-00002.gguf");
        let s2 = dir.path.join("qwen4exp-00002-of-00002.gguf");

        let mut buf1 = Vec::new();
        let write_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        let write_u64_arr_kv = |out: &mut Vec<u8>, key: &str, vals: &[u64]| {
            write_str(out, key);
            out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            out.extend_from_slice(&10u32.to_le_bytes()); // U64
            out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        let mults = [23_703_573_157_769u64, 20_109_073_645_365, 8_052_911_324_071];
        let mut head_offsets = [0u64; PLE_NGRAM_HEADS];
        let mut head_sizes = [0u64; PLE_NGRAM_HEADS];
        let num_rows = 64u64;
        for h in 0..PLE_NGRAM_HEADS {
            head_offsets[h] = (h as u64) * 4;
            head_sizes[h] = 4;
        }
        buf1.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf1.extend_from_slice(&3u32.to_le_bytes());
        buf1.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf1.extend_from_slice(&6u64.to_le_bytes()); // 6 KV entries
        write_str(&mut buf1, "general.architecture");
        buf1.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf1, "qwen4exp");
        write_str(&mut buf1, "split.count");
        buf1.extend_from_slice(&4u32.to_le_bytes());
        buf1.extend_from_slice(&2u32.to_le_bytes());
        write_str(&mut buf1, "qwen4exp.ple.eos_token_id");
        buf1.extend_from_slice(&4u32.to_le_bytes());
        buf1.extend_from_slice(&248_044u32.to_le_bytes());
        write_u64_arr_kv(&mut buf1, "qwen4exp.ple.layer_multipliers", &mults);
        write_u64_arr_kv(&mut buf1, "qwen4exp.ple.head_offsets", &head_offsets);
        write_u64_arr_kv(&mut buf1, "qwen4exp.ple.head_vocab_sizes", &head_sizes);
        write_str(&mut buf1, "token_embd.weight");
        buf1.extend_from_slice(&2u32.to_le_bytes());
        buf1.extend_from_slice(&64u64.to_le_bytes());
        buf1.extend_from_slice(&1u64.to_le_bytes());
        buf1.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf1.extend_from_slice(&0u64.to_le_bytes());
        while !buf1.len().is_multiple_of(DEFAULT_GGUF_ALIGNMENT) {
            buf1.push(0);
        }
        buf1.resize(buf1.len() + 64 * 4, 0);
        fs::write(&s1, &buf1).unwrap();

        let blocks_per_row = PLE_ROW_BYTES / 32; // 4 blocks -> 72 B/row
        let mut iq4_bytes = Vec::with_capacity(num_rows as usize * blocks_per_row * 18);
        for r in 0..num_rows as usize {
            for b in 0..blocks_per_row {
                let d_bits = f16::from_f32(0.05 + 0.01 * ((r + b) as f32)).to_bits();
                let mut qs = [0u8; 16];
                for (j, byte) in qs.iter_mut().enumerate() {
                    let lo = ((r + b + j) & 0x0F) as u8;
                    let hi = ((r * 3 + b + j) & 0x0F) as u8;
                    *byte = lo | (hi << 4);
                }
                let blk = BlockIq4Nl { d: d_bits, qs };
                iq4_bytes.extend_from_slice(bytemuck::bytes_of(&blk));
            }
        }
        let kv2 = vec![
            ("general.architecture", GgufMetaValue::String("qwen4exp".into())),
            ("split.count", GgufMetaValue::U32(2)),
        ];
        write_gguf_file(
            &s2,
            &kv2,
            &[(
                "per_layer_token_embd.weight",
                GgmlType::IQ4_NL,
                &[PLE_ROW_BYTES as u64, num_rows],
                &iq4_bytes,
            )],
        )
        .unwrap();

        let reader = ExternalPleReader::open_gguf(&s1, PleIoMode::Mmap).unwrap();
        assert_eq!(reader.format(), PleRowFormat::Iq4Nl);
        assert_eq!(reader.row_bytes(), 72);
        let params = reader.params().expect("auto-loaded qwen4exp.ple.* KV params");
        assert_eq!(params.eos, 248_044);
        assert_eq!(params.multipliers, [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);

        let mut row_ids = vec![0u64; PLE_NGRAM_HEADS];
        let mut out_f32 = vec![0.0f32; PLE_TOKEN_BYTES];
        reader
            .gather_tokens_f32(&[42], NgramHistory::new(params.eos), &mut row_ids, &mut out_f32)
            .unwrap();
        for (h, &rid) in row_ids.iter().enumerate() {
            let mut expected = [0.0f32; PLE_ROW_BYTES];
            for b in 0..blocks_per_row {
                let off = (rid as usize * blocks_per_row + b) * 18;
                let blk = pod_read_unaligned::<BlockIq4Nl>(&iq4_bytes[off..off + 18]);
                blk.dequantize_block(&mut expected[b * 32..(b + 1) * 32]).unwrap();
            }
            assert_eq!(
                &out_f32[h * PLE_ROW_BYTES..(h + 1) * PLE_ROW_BYTES],
                &expected[..]
            );
        }

        let mut out_int4 = vec![0u8; PLE_NGRAM_HEADS * PLE_INT4_ROW_BYTES];
        reader
            .gather_tokens_int4(&[42], NgramHistory::new(params.eos), &mut row_ids, &mut out_int4)
            .unwrap();
    }
}
