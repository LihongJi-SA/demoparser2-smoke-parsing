use ahash::{AHashMap, RandomState};
use itertools::Itertools;
use memmap2::Mmap;
use parquet::basic::{Compression, ConvertedType, Repetition, Type as PhysicalType};
use parquet::data_type::{BoolType, ByteArray, ByteArrayType, FloatType, Int32Type, Int64Type};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::{SerializedColumnWriter, SerializedFileWriter};
use parquet::record::Field as ParquetField;
use parquet::schema::types::Type as ParquetType;
use parser::first_pass::parser_settings::create_mmap;
use parser::first_pass::parser_settings::rm_map_user_friendly_names;
use parser::first_pass::parser_settings::rm_user_friendly_names;
use parser::first_pass::parser_settings::FirstPassParser;
use parser::first_pass::parser_settings::ParserInputs;
use parser::first_pass::prop_controller::TICK_ID;
use parser::first_pass::read_bits::DemoParserError;
use parser::parse_demo::DemoOutput;
use parser::parse_demo::Parser;
use parser::second_pass::game_events::EventField;
use parser::second_pass::game_events::GameEvent;
use parser::second_pass::parser_settings::create_huffman_lookup_table;
use parser::second_pass::variants::VarVec;
use parser::second_pass::variants::Variant;
use pyo3::exceptions::PyValueError;
use pyo3::impl_::frompyobject::extract_struct_field;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3::types::PyDict;
use pyo3::types::PyList;
use pyo3::IntoPyObjectExt;
use pyo3::{intern, Python};
use pyo3::{PyAny, PyResult};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::sync::Arc;

use pyo3::create_exception;
create_exception!(demoparser2_smoke_parsing, Exception, pyo3::exceptions::PyException);

const SMOKE_GRID_DIM: usize = 32;
const SMOKE_GRID_ROWS: usize = SMOKE_GRID_DIM * SMOKE_GRID_DIM;
const SMOKE_ROW_MASK: u32 = u32::MAX;
const SMOKE_VOXEL_SIZE: f64 = 20.0;
const SMOKE_GRID_CENTER: f64 = 15.5;
// The engine fills four 20-unit sub-cells out from each seed through clear space.
const SMOKE_FILL_STEPS: u8 = 4;

struct SmokeProjectionSample {
    seq: u16,
    phase: u8,
    voxel_count: usize,
    cells: Vec<[f64; 4]>,
}

fn smoke_demorton3(index: u16, bits: usize) -> (usize, usize, usize) {
    let mut x = 0usize;
    let mut y = 0usize;
    let mut z = 0usize;
    let value = usize::from(index);
    for bit in 0..bits {
        x |= ((value >> (3 * bit)) & 1) << bit;
        y |= ((value >> (3 * bit + 1)) & 1) << bit;
        z |= ((value >> (3 * bit + 2)) & 1) << bit;
    }
    (x, y, z)
}

fn smoke_free_rows(masks: &HashMap<u16, u64>) -> [u32; SMOKE_GRID_ROWS] {
    let mut free = [0u32; SMOKE_GRID_ROWS];
    if masks.is_empty() {
        // Seed-only fixture: no rejection data, so every cell is available.
        for row in free.iter_mut() {
            *row = SMOKE_ROW_MASK;
        }
        return free;
    }
    for (&cell_index, &mask) in masks {
        let (cell_x, cell_y, cell_z) = smoke_demorton3(cell_index, 3);
        for bit in 0..64u16 {
            if (mask >> bit) & 1 != 0 {
                continue; // map/rejected: the cloud cannot fill this cell
            }
            let (sub_x, sub_y, sub_z) = smoke_demorton3(bit, 2);
            let x = cell_x * 4 + sub_x;
            let y = cell_y * 4 + sub_y;
            let z = cell_z * 4 + sub_z;
            if x < SMOKE_GRID_DIM && y < SMOKE_GRID_DIM && z < SMOKE_GRID_DIM {
                free[x * SMOKE_GRID_DIM + y] |= 1u32 << z;
            }
        }
    }
    free
}

fn smoke_fill_from_seeds(
    seeds: &HashMap<(u8, u8, u8), u8>,
    masks: &HashMap<u16, u64>,
) -> [u32; SMOKE_GRID_ROWS] {
    let free = smoke_free_rows(masks);
    let mut occupied = [0u32; SMOKE_GRID_ROWS];
    let mut frontier = [0u32; SMOKE_GRID_ROWS];
    for (&(x, y, z), &density) in seeds {
        if density == 0
            || usize::from(x) >= SMOKE_GRID_DIM
            || usize::from(y) >= SMOKE_GRID_DIM
            || usize::from(z) >= SMOKE_GRID_DIM
        {
            continue;
        }
        let row = usize::from(x) * SMOKE_GRID_DIM + usize::from(y);
        let bit = 1u32 << z;
        if free[row] & bit != 0 {
            frontier[row] |= bit;
            occupied[row] |= bit;
        }
    }
    for _ in 0..SMOKE_FILL_STEPS {
        let mut next = [0u32; SMOKE_GRID_ROWS];
        for x in 0..SMOKE_GRID_DIM {
            for y in 0..SMOKE_GRID_DIM {
                let row = x * SMOKE_GRID_DIM + y;
                let bits = frontier[row];
                if bits == 0 {
                    continue;
                }
                // Z neighbours stay within the same 32-bit row.
                let z_bits = (bits << 1) | (bits >> 1);
                next[row] |= z_bits & free[row] & !occupied[row];
                // X/Y neighbours move the whole row of bits.
                if x > 0 {
                    let n = row - SMOKE_GRID_DIM;
                    next[n] |= bits & free[n] & !occupied[n];
                }
                if x + 1 < SMOKE_GRID_DIM {
                    let n = row + SMOKE_GRID_DIM;
                    next[n] |= bits & free[n] & !occupied[n];
                }
                if y > 0 {
                    let n = row - 1;
                    next[n] |= bits & free[n] & !occupied[n];
                }
                if y + 1 < SMOKE_GRID_DIM {
                    let n = row + 1;
                    next[n] |= bits & free[n] & !occupied[n];
                }
            }
        }
        if next.iter().all(|&bits| bits == 0) {
            break;
        }
        for row in 0..SMOKE_GRID_ROWS {
            occupied[row] |= next[row];
        }
        frontier = next;
    }
    occupied
}

fn smoke_project(
    seeds: &HashMap<(u8, u8, u8), u8>,
    masks: &HashMap<u16, u64>,
    origin: [f64; 3],
) -> (Vec<[f64; 4]>, usize) {
    let filled = smoke_fill_from_seeds(seeds, masks);
    let mut cells: Vec<[f64; 4]> = Vec::new();
    let mut voxel_count = 0usize;
    for x in 0..SMOKE_GRID_DIM {
        for y in 0..SMOKE_GRID_DIM {
            let bits = filled[x * SMOKE_GRID_DIM + y];
            if bits == 0 {
                continue;
            }
            voxel_count += bits.count_ones() as usize;
            let min_z = bits.trailing_zeros() as usize;
            let max_z = (u32::BITS - 1 - bits.leading_zeros()) as usize;
            let wx = (((x as f64 - SMOKE_GRID_CENTER) * SMOKE_VOXEL_SIZE + origin[0]) * 2.0)
                .round_ties_even()
                / 2.0;
            let wy = (((y as f64 - SMOKE_GRID_CENTER) * SMOKE_VOXEL_SIZE + origin[1]) * 2.0)
                .round_ties_even()
                / 2.0;
            let z_values = [min_z, max_z];
            let z_count = if min_z == max_z { 1 } else { 2 };
            for &z in &z_values[..z_count] {
                let wz = (((z as f64 - SMOKE_GRID_CENTER) * SMOKE_VOXEL_SIZE + origin[2]) * 2.0)
                    .round_ties_even()
                    / 2.0;
                cells.push([wx, wy, wz, 1.0]);
            }
        }
    }
    (cells, voxel_count)
}

fn decode_smoke_projection_samples(
    data: &[u8],
    declared_size: usize,
    origin: [f64; 3],
    max_seq: Option<u16>,
) -> Result<Vec<SmokeProjectionSample>, String> {
    let end = declared_size.min(data.len());
    let limit = max_seq.unwrap_or(u16::MAX);
    let mut offset = 0usize;
    let mut ready = false;
    let mut seeds: HashMap<(u8, u8, u8), u8> = HashMap::new();
    let mut masks: HashMap<u16, u64> = HashMap::new();
    let mut samples = Vec::new();
    while offset + 4 <= end {
        let seq = u16::from_le_bytes([data[offset], data[offset + 1]]);
        let length = usize::from(u16::from_le_bytes([data[offset + 2], data[offset + 3]]));
        let payload_start = offset + 4;
        let payload_end = payload_start + length;
        if payload_end > end {
            return Err(format!("smoke voxel record at offset {offset} overruns declared size {end}"));
        }
        offset = payload_end;
        if seq > limit || length < 2 {
            continue;
        }
        let blob = &data[payload_start..payload_end];
        let phase = blob[0];
        let frame_type = blob[1];
        let mut changed = false;
        if frame_type == 3 {
            if blob.len() < 3 {
                continue;
            }
            let count = usize::from(blob[2]);
            let mut cursor = 3usize;
            let seed_end = cursor + count * 8;
            if seed_end + 2 > blob.len() {
                continue;
            }
            seeds.clear();
            for _ in 0..count {
                let density = blob[cursor + 3];
                if density > 0 {
                    seeds.insert((blob[cursor], blob[cursor + 1], blob[cursor + 2]), density);
                }
                cursor += 8;
            }
            let mask_count = usize::from(u16::from_le_bytes([blob[cursor], blob[cursor + 1]]));
            cursor += 2;
            if cursor + mask_count * 10 > blob.len() {
                continue;
            }
            masks.clear();
            for _ in 0..mask_count {
                let cell = u16::from_le_bytes([blob[cursor], blob[cursor + 1]]);
                let mask = u64::from_le_bytes(blob[cursor + 2..cursor + 10].try_into().unwrap());
                masks.insert(cell, mask);
                cursor += 10;
            }
            ready = true;
            changed = true;
        } else if frame_type == 2 && ready && blob.len() >= 4 {
            let mask_count = usize::from(u16::from_le_bytes([blob[2], blob[3]]));
            let mut cursor = 4usize;
            if cursor + mask_count * 10 <= blob.len() {
                for _ in 0..mask_count {
                    let cell = u16::from_le_bytes([blob[cursor], blob[cursor + 1]]);
                    let mask = u64::from_le_bytes(blob[cursor + 2..cursor + 10].try_into().unwrap());
                    masks.insert(cell, mask);
                    cursor += 10;
                }
                changed = mask_count > 0;
            }
        }
        if changed {
            let (cells, voxel_count) = smoke_project(&seeds, &masks, origin);
            samples.push(SmokeProjectionSample {
                seq,
                phase,
                voxel_count,
                cells,
            });
        }
    }
    Ok(samples)
}

fn native_columns(
    py: Python<'_>,
    columns: Vec<(String, Py<PyAny>)>,
    column_order: Vec<String>,
) -> PyResult<Py<PyAny>> {
    let mut columns_by_name: HashMap<String, Py<PyAny>> = columns.into_iter().collect();
    let data = PyDict::new(py);
    for name in column_order {
        if let Some(values) = columns_by_name.remove(&name) {
            data.set_item(name, values)?;
        }
    }
    data.into_py_any(py)
}

fn demo_output_dataframe(py: Python<'_>, output: &DemoOutput) -> PyResult<Py<PyAny>> {
    let mut columns = vec![];
    let mut arrow_names = vec![];
    let mut object_names = vec![];
    let mut object_columns = vec![];

    for prop_info in &output.prop_controller.prop_infos {
        let Some(column) = output.df.get(&prop_info.id) else {
            continue;
        };
        match &column.data {
            Some(VarVec::F32(data)) => {
                arrow_names.push(prop_info.prop_friendly_name.clone());
                columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::I32(data)) => {
                arrow_names.push(prop_info.prop_friendly_name.clone());
                columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::U64(data)) => {
                arrow_names.push(prop_info.prop_friendly_name.clone());
                columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::U32(data)) => {
                arrow_names.push(prop_info.prop_friendly_name.clone());
                columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::Bool(data)) => {
                arrow_names.push(prop_info.prop_friendly_name.clone());
                columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::String(data)) => {
                arrow_names.push(prop_info.prop_friendly_name.clone());
                columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::StringVec(data)) => {
                object_names.push(prop_info.prop_friendly_name.clone());
                object_columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::U64Vec(data)) => {
                object_names.push(prop_info.prop_friendly_name.clone());
                object_columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::XYZVec(data)) => {
                object_names.push(prop_info.prop_friendly_name.clone());
                object_columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::U32Vec(data)) => {
                object_names.push(prop_info.prop_friendly_name.clone());
                object_columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::U8Vec(data)) => {
                object_names.push(prop_info.prop_friendly_name.clone());
                let py_list = PyList::empty(py);
                for bytes in data {
                    match bytes {
                        Some(bytes) => py_list.append(PyBytes::new(py, bytes))?,
                        None => py_list.append(py.None())?,
                    }
                }
                object_columns.push(py_list.into_py_any(py)?);
            }
            Some(VarVec::BoolVec(data)) => {
                object_names.push(prop_info.prop_friendly_name.clone());
                object_columns.push(data.into_py_any(py)?);
            }
            Some(VarVec::VecXYZList(data)) => {
                object_names.push(prop_info.prop_friendly_name.clone());
                object_columns.push(data.into_py_any(py)?);
            }
            _ => {}
        }
    }

    let mut named_columns: Vec<(String, Py<PyAny>)> =
        arrow_names.iter().cloned().zip(columns).collect();
    named_columns.extend(object_names.iter().cloned().zip(object_columns));
    let mut column_order: Vec<String> = object_names.iter().rev().cloned().collect();
    column_order.extend(arrow_names);
    native_columns(py, named_columns, column_order)
}

fn replay_parquet_field(name: &str, data: &VarVec) -> Result<ParquetType, String> {
    let (physical_type, converted_type) = match data {
        VarVec::Bool(_) => (PhysicalType::BOOLEAN, ConvertedType::NONE),
        VarVec::I32(_) => (PhysicalType::INT32, ConvertedType::NONE),
        VarVec::F32(_) => (PhysicalType::FLOAT, ConvertedType::NONE),
        VarVec::U32(_) => (PhysicalType::INT32, ConvertedType::UINT_32),
        VarVec::U64(_) => (PhysicalType::INT64, ConvertedType::UINT_64),
        VarVec::String(_) | VarVec::StringVec(_) => (PhysicalType::BYTE_ARRAY, ConvertedType::UTF8),
        other => return Err(format!("unsupported replay parquet column type: {other:?}")),
    };
    ParquetType::primitive_type_builder(name, physical_type)
        .with_repetition(Repetition::OPTIONAL)
        .with_converted_type(converted_type)
        .build()
        .map_err(|error| error.to_string())
}

fn replay_parquet_write_column(
    column: &mut SerializedColumnWriter<'_>,
    data: &VarVec,
    indices: &[usize],
) -> Result<(), String> {
    match data {
        VarVec::Bool(source) => {
            let mut values = Vec::with_capacity(indices.len());
            let mut definitions = Vec::with_capacity(indices.len());
            for index in indices {
                match source[*index] {
                    Some(value) => {
                        definitions.push(1);
                        values.push(value);
                    }
                    None => definitions.push(0),
                }
            }
            column
                .typed::<BoolType>()
                .write_batch(&values, Some(&definitions), None)
                .map_err(|error| error.to_string())?;
        }
        VarVec::I32(source) => {
            let mut values = Vec::with_capacity(indices.len());
            let mut definitions = Vec::with_capacity(indices.len());
            for index in indices {
                match source[*index] {
                    Some(value) => {
                        definitions.push(1);
                        values.push(value);
                    }
                    None => definitions.push(0),
                }
            }
            column
                .typed::<Int32Type>()
                .write_batch(&values, Some(&definitions), None)
                .map_err(|error| error.to_string())?;
        }
        VarVec::F32(source) => {
            let mut values = Vec::with_capacity(indices.len());
            let mut definitions = Vec::with_capacity(indices.len());
            for index in indices {
                match source[*index] {
                    Some(value) => {
                        definitions.push(1);
                        values.push(value);
                    }
                    None => definitions.push(0),
                }
            }
            column
                .typed::<FloatType>()
                .write_batch(&values, Some(&definitions), None)
                .map_err(|error| error.to_string())?;
        }
        VarVec::U32(source) => {
            let mut values = Vec::with_capacity(indices.len());
            let mut definitions = Vec::with_capacity(indices.len());
            for index in indices {
                match source[*index] {
                    Some(value) => {
                        definitions.push(1);
                        values.push(value as i32);
                    }
                    None => definitions.push(0),
                }
            }
            column
                .typed::<Int32Type>()
                .write_batch(&values, Some(&definitions), None)
                .map_err(|error| error.to_string())?;
        }
        VarVec::U64(source) => {
            let mut values = Vec::with_capacity(indices.len());
            let mut definitions = Vec::with_capacity(indices.len());
            for index in indices {
                match source[*index] {
                    Some(value) => {
                        definitions.push(1);
                        values.push(value as i64);
                    }
                    None => definitions.push(0),
                }
            }
            column
                .typed::<Int64Type>()
                .write_batch(&values, Some(&definitions), None)
                .map_err(|error| error.to_string())?;
        }
        VarVec::String(source) => {
            let mut values = Vec::with_capacity(indices.len());
            let mut definitions = Vec::with_capacity(indices.len());
            for index in indices {
                match source[*index].as_deref() {
                    Some(value) => {
                        definitions.push(1);
                        values.push(ByteArray::from(value));
                    }
                    None => definitions.push(0),
                }
            }
            column
                .typed::<ByteArrayType>()
                .write_batch(&values, Some(&definitions), None)
                .map_err(|error| error.to_string())?;
        }
        // Repeated inventory strings dominate the replay payload. Store the compact
        // JSON representation as a dictionary-compressible UTF-8 Parquet column.
        VarVec::StringVec(source) => {
            let values: Result<Vec<ByteArray>, String> = indices
                .iter()
                .map(|index| {
                    serde_json::to_string(&source[*index])
                        .map(|value| ByteArray::from(value.as_str()))
                        .map_err(|error| error.to_string())
                })
                .collect();
            let definitions = vec![1; indices.len()];
            column
                .typed::<ByteArrayType>()
                .write_batch(&values?, Some(&definitions), None)
                .map_err(|error| error.to_string())?;
        }
        other => return Err(format!("unsupported replay parquet column type: {other:?}")),
    }
    Ok(())
}

fn replay_parquet_append_field(
    py: Python<'_>,
    list: &Bound<'_, PyList>,
    field: ParquetField,
) -> PyResult<()> {
    match field {
        ParquetField::Null => list.append(py.None()),
        ParquetField::Bool(value) => list.append(value),
        ParquetField::Byte(value) => list.append(value),
        ParquetField::Short(value) => list.append(value),
        ParquetField::Int(value) => list.append(value),
        ParquetField::Long(value) => list.append(value),
        ParquetField::UByte(value) => list.append(value),
        ParquetField::UShort(value) => list.append(value),
        ParquetField::UInt(value) => list.append(value),
        ParquetField::ULong(value) => list.append(value),
        ParquetField::Float16(value) => list.append(f32::from(value)),
        ParquetField::Float(value) => list.append(value),
        ParquetField::Double(value) => list.append(value),
        ParquetField::Str(value) => list.append(value),
        ParquetField::Bytes(value) => list.append(PyBytes::new(py, value.data())),
        ParquetField::Date(value) => list.append(value),
        ParquetField::TimeMillis(value) => list.append(value),
        ParquetField::TimeMicros(value) => list.append(value),
        ParquetField::TimestampMillis(value) => list.append(value),
        ParquetField::TimestampMicros(value) => list.append(value),
        other => Err(Exception::new_err(format!(
            "unsupported replay parquet read field: {other:?}"
        ))),
    }
}

fn replay_parquet_dataframe(
    py: Python<'_>,
    rows: Vec<parquet::record::Row>,
) -> PyResult<Py<PyAny>> {
    let Some(first_row) = rows.first() else {
        return native_columns(py, vec![], vec![]);
    };
    let names: Vec<String> = first_row
        .get_column_iter()
        .map(|(name, _)| name.clone())
        .collect();
    let lists: Vec<Bound<'_, PyList>> = names.iter().map(|_| PyList::empty(py)).collect();
    for row in rows {
        let columns = row.into_columns();
        if columns.len() != lists.len() {
            return Err(Exception::new_err(
                "inconsistent replay parquet row column count",
            ));
        }
        for (column_index, (_, field)) in columns.into_iter().enumerate() {
            replay_parquet_append_field(py, &lists[column_index], field)?;
        }
    }
    let columns = names
        .iter()
        .cloned()
        .zip(lists.into_iter().map(|list| list.into_py_any(py).unwrap()))
        .collect();
    native_columns(py, columns, names)
}

const REPLAY_BINARY_MAGIC: &[u8; 8] = b"CS2RPL01";
const REPLAY_BINARY_VERSION: u16 = 1;

#[derive(Default)]
struct ReplayBinaryRow {
    steamid: u64,
    name_id: u32,
    team_num: i8,
    flags: u8,
    health: u16,
    armor: u16,
    balance: i32,
    equipment_value: i32,
    x: f32,
    y: f32,
    z: f32,
    yaw: f32,
    flash_duration: f32,
    inventory_id: u32,
    active_weapon_id: u32,
    active_weapon_name_id: u32,
    player_color_id: u32,
}

fn replay_field_i64(field: &ParquetField) -> Option<i64> {
    match field {
        ParquetField::Byte(value) => Some(i64::from(*value)),
        ParquetField::Short(value) => Some(i64::from(*value)),
        ParquetField::Int(value) => Some(i64::from(*value)),
        ParquetField::Long(value) => Some(*value),
        ParquetField::UByte(value) => Some(i64::from(*value)),
        ParquetField::UShort(value) => Some(i64::from(*value)),
        ParquetField::UInt(value) => Some(i64::from(*value)),
        ParquetField::ULong(value) => i64::try_from(*value).ok(),
        _ => None,
    }
}

fn replay_field_u64(field: &ParquetField) -> Option<u64> {
    match field {
        ParquetField::Byte(value) => u64::try_from(*value).ok(),
        ParquetField::Short(value) => u64::try_from(*value).ok(),
        ParquetField::Int(value) => u64::try_from(*value).ok(),
        ParquetField::Long(value) => u64::try_from(*value).ok(),
        ParquetField::UByte(value) => Some(u64::from(*value)),
        ParquetField::UShort(value) => Some(u64::from(*value)),
        ParquetField::UInt(value) => Some(u64::from(*value)),
        ParquetField::ULong(value) => Some(*value),
        _ => None,
    }
}

fn replay_field_f32(field: &ParquetField) -> Option<f32> {
    match field {
        ParquetField::Float16(value) => Some(f32::from(*value)),
        ParquetField::Float(value) => Some(*value),
        ParquetField::Double(value) => Some(*value as f32),
        other => replay_field_i64(other).map(|value| value as f32),
    }
}

fn replay_field_bool(field: &ParquetField) -> Option<bool> {
    match field {
        ParquetField::Bool(value) => Some(*value),
        other => replay_field_i64(other).map(|value| value != 0),
    }
}

fn replay_intern_string(
    value: &str,
    ids: &mut AHashMap<String, u32>,
    values: &mut Vec<String>,
) -> u32 {
    if value.is_empty() {
        return 0;
    }
    if let Some(id) = ids.get(value) {
        return *id;
    }
    let id = values.len() as u32;
    let owned = value.to_string();
    ids.insert(owned.clone(), id);
    values.push(owned);
    id
}

fn replay_intern_field(
    field: &ParquetField,
    ids: &mut AHashMap<String, u32>,
    values: &mut Vec<String>,
    stringify_number: bool,
) -> u32 {
    match field {
        ParquetField::Str(value) => replay_intern_string(value, ids, values),
        ParquetField::Bytes(value) => std::str::from_utf8(value.data())
            .ok()
            .map(|text| replay_intern_string(text, ids, values))
            .unwrap_or(0),
        other if stringify_number => replay_field_i64(other)
            .map(|number| replay_intern_string(&number.to_string(), ids, values))
            .unwrap_or(0),
        _ => 0,
    }
}

fn replay_packet_align(packet: &mut Vec<u8>, alignment: usize) {
    let padding = (alignment - (packet.len() % alignment)) % alignment;
    packet.resize(packet.len() + padding, 0);
}

fn replay_packet_u16(packet: &mut Vec<u8>, value: u16) {
    packet.extend_from_slice(&value.to_le_bytes());
}

fn replay_packet_u32(packet: &mut Vec<u8>, value: u32) {
    packet.extend_from_slice(&value.to_le_bytes());
}

fn replay_packet_i32(packet: &mut Vec<u8>, value: i32) {
    packet.extend_from_slice(&value.to_le_bytes());
}

fn replay_packet_u64(packet: &mut Vec<u8>, value: u64) {
    packet.extend_from_slice(&value.to_le_bytes());
}

fn replay_packet_f32(packet: &mut Vec<u8>, value: f32) {
    packet.extend_from_slice(&value.to_le_bytes());
}

fn replay_parquet_binary_packet(
    parquet_path: &str,
    row_group: usize,
    sample_ticks: Vec<i32>,
    metadata_json: &str,
) -> Result<Vec<u8>, String> {
    if sample_ticks.is_empty() {
        return Err("sample_ticks must not be empty".to_string());
    }
    let file =
        File::open(parquet_path).map_err(|error| format!("open replay parquet failed: {error}"))?;
    let reader = SerializedFileReader::new(file)
        .map_err(|error| format!("read replay parquet metadata failed: {error}"))?;
    if row_group >= reader.num_row_groups() {
        return Err(format!("row_group {row_group} is out of range"));
    }
    let row_group_reader = reader
        .get_row_group(row_group)
        .map_err(|error| format!("open replay row group failed: {error}"))?;
    let rows = row_group_reader
        .get_row_iter(None)
        .map_err(|error| format!("open replay row iterator failed: {error}"))?;
    let tick_to_frame: AHashMap<i32, usize> = sample_ticks
        .iter()
        .copied()
        .enumerate()
        .map(|(index, tick)| (tick, index))
        .collect();
    let mut rows_by_frame: Vec<Vec<ReplayBinaryRow>> =
        (0..sample_ticks.len()).map(|_| Vec::new()).collect();
    let mut string_ids = AHashMap::default();
    let mut strings = vec![String::new()];
    string_ids.insert(String::new(), 0);

    for row_result in rows {
        let row = row_result.map_err(|error| format!("read replay row failed: {error}"))?;
        let mut tick = None;
        let mut packed = ReplayBinaryRow::default();
        for (name, field) in row.into_columns() {
            match name.as_str() {
                "tick" => {
                    tick = replay_field_i64(&field).and_then(|value| i32::try_from(value).ok())
                }
                "steamid" => packed.steamid = replay_field_u64(&field).unwrap_or(0),
                "name" => {
                    packed.name_id =
                        replay_intern_field(&field, &mut string_ids, &mut strings, false)
                }
                "team_num" => {
                    packed.team_num = replay_field_i64(&field)
                        .and_then(|value| i8::try_from(value).ok())
                        .unwrap_or(-1)
                }
                "X" => packed.x = replay_field_f32(&field).unwrap_or(0.0),
                "Y" => packed.y = replay_field_f32(&field).unwrap_or(0.0),
                "Z" => packed.z = replay_field_f32(&field).unwrap_or(0.0),
                "yaw" => packed.yaw = replay_field_f32(&field).unwrap_or(0.0),
                "is_alive" if replay_field_bool(&field).unwrap_or(false) => packed.flags |= 1,
                "has_helmet" if replay_field_bool(&field).unwrap_or(false) => packed.flags |= 2,
                "has_defuser" if replay_field_bool(&field).unwrap_or(false) => packed.flags |= 4,
                "has_c4" if replay_field_bool(&field).unwrap_or(false) => packed.flags |= 8,
                "health" => {
                    packed.health = replay_field_i64(&field)
                        .and_then(|value| u16::try_from(value.max(0)).ok())
                        .unwrap_or(0)
                }
                "armor" => {
                    packed.armor = replay_field_i64(&field)
                        .and_then(|value| u16::try_from(value.max(0)).ok())
                        .unwrap_or(0)
                }
                "balance" => {
                    packed.balance = replay_field_i64(&field)
                        .and_then(|value| i32::try_from(value.max(0)).ok())
                        .unwrap_or(0)
                }
                "current_equip_value" => {
                    packed.equipment_value = replay_field_i64(&field)
                        .and_then(|value| i32::try_from(value.max(0)).ok())
                        .unwrap_or(0)
                }
                "inventory" => {
                    packed.inventory_id =
                        replay_intern_field(&field, &mut string_ids, &mut strings, false)
                }
                "active_weapon" => {
                    packed.active_weapon_id =
                        replay_intern_field(&field, &mut string_ids, &mut strings, false)
                }
                "active_weapon_name" => {
                    packed.active_weapon_name_id =
                        replay_intern_field(&field, &mut string_ids, &mut strings, false)
                }
                "flash_duration" => {
                    packed.flash_duration = replay_field_f32(&field).unwrap_or(0.0).max(0.0)
                }
                "player_color" => {
                    packed.player_color_id =
                        replay_intern_field(&field, &mut string_ids, &mut strings, true)
                }
                _ => {}
            }
        }
        if packed.team_num != 2 && packed.team_num != 3 {
            continue;
        }
        if let Some(frame_index) = tick.and_then(|value| tick_to_frame.get(&value).copied()) {
            rows_by_frame[frame_index].push(packed);
        }
    }

    let mut frame_offsets = Vec::with_capacity(sample_ticks.len() + 1);
    let row_count = rows_by_frame.iter().map(Vec::len).sum::<usize>();
    let mut flat_rows = Vec::with_capacity(row_count);
    for frame_rows in rows_by_frame {
        frame_offsets.push(flat_rows.len() as u32);
        flat_rows.extend(frame_rows);
    }
    frame_offsets.push(flat_rows.len() as u32);

    let mut metadata: serde_json::Value = serde_json::from_str(metadata_json)
        .map_err(|error| format!("invalid metadata JSON: {error}"))?;
    let metadata_object = metadata
        .as_object_mut()
        .ok_or_else(|| "metadata JSON must be an object".to_string())?;
    metadata_object.insert(
        "protocol".to_string(),
        serde_json::Value::String("cs2-replay-binary-v1".to_string()),
    );
    metadata_object.insert(
        "frame_count".to_string(),
        serde_json::Value::from(sample_ticks.len() as u64),
    );
    metadata_object.insert(
        "row_count".to_string(),
        serde_json::Value::from(flat_rows.len() as u64),
    );
    metadata_object.insert(
        "strings".to_string(),
        serde_json::Value::Array(strings.into_iter().map(serde_json::Value::String).collect()),
    );
    let header = serde_json::to_vec(&metadata)
        .map_err(|error| format!("serialize replay binary metadata failed: {error}"))?;
    let mut packet =
        Vec::with_capacity(header.len() + sample_ticks.len() * 8 + flat_rows.len() * 62 + 64);
    packet.extend_from_slice(REPLAY_BINARY_MAGIC);
    replay_packet_u16(&mut packet, REPLAY_BINARY_VERSION);
    replay_packet_u16(&mut packet, 0);
    replay_packet_u32(&mut packet, header.len() as u32);
    packet.extend_from_slice(&header);
    replay_packet_align(&mut packet, 4);
    for tick in &sample_ticks {
        replay_packet_i32(&mut packet, *tick);
    }
    for offset in &frame_offsets {
        replay_packet_u32(&mut packet, *offset);
    }
    replay_packet_align(&mut packet, 8);
    for row in &flat_rows {
        replay_packet_u64(&mut packet, row.steamid);
    }
    for row in &flat_rows {
        replay_packet_u32(&mut packet, row.name_id);
    }
    for row in &flat_rows {
        packet.push(row.team_num as u8);
    }
    for row in &flat_rows {
        packet.push(row.flags);
    }
    replay_packet_align(&mut packet, 2);
    for row in &flat_rows {
        replay_packet_u16(&mut packet, row.health);
    }
    for row in &flat_rows {
        replay_packet_u16(&mut packet, row.armor);
    }
    replay_packet_align(&mut packet, 4);
    for row in &flat_rows {
        replay_packet_i32(&mut packet, row.balance);
    }
    for row in &flat_rows {
        replay_packet_i32(&mut packet, row.equipment_value);
    }
    let f32_getters: [fn(&ReplayBinaryRow) -> f32; 5] = [
        |row: &ReplayBinaryRow| row.x,
        |row: &ReplayBinaryRow| row.y,
        |row: &ReplayBinaryRow| row.z,
        |row: &ReplayBinaryRow| row.yaw,
        |row: &ReplayBinaryRow| row.flash_duration,
    ];
    for getter in f32_getters {
        for row in &flat_rows {
            replay_packet_f32(&mut packet, getter(row));
        }
    }
    let u32_getters: [fn(&ReplayBinaryRow) -> u32; 4] = [
        |row: &ReplayBinaryRow| row.inventory_id,
        |row: &ReplayBinaryRow| row.active_weapon_id,
        |row: &ReplayBinaryRow| row.active_weapon_name_id,
        |row: &ReplayBinaryRow| row.player_color_id,
    ];
    for getter in u32_getters {
        for row in &flat_rows {
            replay_packet_u32(&mut packet, getter(row));
        }
    }
    Ok(packet)
}

#[derive(Clone)]
struct PyVariant(Variant);

impl<'py> FromPyObject<'_, 'py> for PyVariant {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        if let Ok(val) = obj.extract::<bool>() {
            Ok(Self(Variant::Bool(val)))
        } else if let Ok(val) = obj.extract::<String>() {
            Ok(Self(Variant::String(val)))
        } else if let Ok(val) = obj.extract::<i32>() {
            Ok(Self(Variant::I32(val)))
        } else if let Ok(val) = obj.extract::<u32>() {
            Ok(Self(Variant::U32(val)))
        } else if let Ok(val) = obj.extract::<u64>() {
            Ok(Self(Variant::U64(val)))
        } else if let Ok(val) = obj.extract::<f32>() {
            Ok(Self(Variant::F32(val)))
        } else {
            Err(PyValueError::new_err("Unsupported type for Variant"))
        }
    }
}

#[pyclass]
struct WantedPropState {
    prop: String,
    state: PyVariant,
}

#[pymethods]
impl WantedPropState {
    #[new]
    const fn new(prop: String, state: PyVariant) -> Self {
        Self { prop, state }
    }
}

impl<'py> FromPyObject<'_, 'py> for WantedPropState {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        // First try to downcast the object
        if let Ok(bound) = obj.cast::<Self>() {
            // If the downcast succeeds, manually clone the fields
            let inner = bound.try_borrow()?;
            Ok(Self {
                prop: inner.prop.clone(),
                state: inner.state.clone(),
            })
        } else {
            // If the downcast fails, fall back to extracting via getattr
            Ok(Self {
                prop: extract_struct_field(
                    &obj.getattr(intern!(obj.py(), "prop"))?,
                    "WantedPropState",
                    "prop",
                )?,
                state: extract_struct_field(
                    &obj.getattr(intern!(obj.py(), "state"))?,
                    "WantedPropState",
                    "state",
                )?,
            })
        }
    }
}

#[pymethods]
impl DemoParser {
    #[new]
    pub fn py_new(demo_path: String) -> PyResult<Self> {
        let mmap = match create_mmap(demo_path.clone()) {
            Ok(mmap) => mmap,
            Err(e) => return Err(Exception::new_err(format!("{e}. File name: {demo_path}"))),
        };
        let huf = create_huffman_lookup_table();
        Ok(Self { mmap, huf })
    }

    /// Parses header message (different from the first 16 bytes of the file)
    /// Should have the following fields:
    ///
    /// "addons", "server_name", "demo_file_stamp", "network_protocol",
    /// "map_name", "fullpackets_version", "allow_clientside_entities",
    /// "allow_clientside_particles", "demo_version_name", "demo_version_guid",
    /// "client_name", "game_directory"
    pub fn parse_header(&self, py: Python<'_>) -> PyResult<HashMap<String, String, RandomState>> {
        let settings = ParserInputs {
            real_name_to_og_name: AHashMap::default(),
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: vec![],
            wanted_prop_states: AHashMap::default(),
            wanted_events: vec![],
            parse_ents: false,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = FirstPassParser::new(&settings);
        let output: HashMap<_, _, _> = match parser.parse_header_only(&self.mmap) {
            Ok(output) => output.into(),
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        Ok(output)
    }

    /// Returns the names of game events present in the demo
    pub fn list_updated_fields(&self, _py: Python<'_>) -> PyResult<Vec<String>> {
        let settings = ParserInputs {
            real_name_to_og_name: AHashMap::default(),
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: vec![],
            wanted_prop_states: AHashMap::default(),
            wanted_events: vec!["none".to_string()],
            parse_ents: true,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: false,
            list_props: true,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        Ok(output.uniq_prop_names)
    }
    pub fn list_game_events(&self, _py: Python<'_>) -> PyResult<Vec<String>> {
        let settings = ParserInputs {
            real_name_to_og_name: AHashMap::default(),
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: vec![],
            wanted_prop_states: AHashMap::default(),
            wanted_events: vec!["all".to_string()],
            parse_ents: false,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: false,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        Ok(output.game_events_counter.into_iter().collect_vec())
    }

    /// Returns all coordinates of all grenades along with info about thrower.
    ///
    /// Example:
    ///          X           Y       Z  tick  thrower_steamid grenade_type
    /// 0 -388.875  1295.46875 -5120.0   982              NaN    HeGrenade
    /// 1 -388.875  1295.46875 -5120.0   983              NaN    HeGrenade
    /// 2 -388.875  1295.46875 -5120.0   983              NaN    HeGrenade
    #[pyo3(signature = (*, extra=None, grenades=true))]
    pub fn parse_grenades(
        &self,
        py: Python<'_>,
        extra: Option<Vec<String>>,
        grenades: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        // This function works similarly to parse_ticks but collects the props from grenades instead.
        let wanted_other_props = extra.unwrap_or_default();
        let grenades = grenades.unwrap_or_default();
        let real_other_props = match rm_user_friendly_names(&wanted_other_props) {
            Ok(real_props) => real_props,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };
        let mut real_name_to_og_name = AHashMap::default();
        for (real_name, user_friendly_name) in real_other_props.iter().zip(&wanted_other_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }
        let settings = ParserInputs {
            real_name_to_og_name,
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: real_other_props,
            wanted_events: vec![],
            wanted_prop_states: AHashMap::default(),
            parse_ents: true,
            wanted_ticks: vec![],
            parse_projectiles: true,
            parse_grenades: grenades,
            parse_infernos: false,
            only_header: false,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };

        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let mut all_series = vec![];
        let mut all_pyobjects = vec![];
        let prop_infos = output.prop_controller.prop_infos;
        let mut df_column_names_arrow = vec![];
        let mut df_column_names_py = vec![];

        for prop_info in prop_infos {
            if output.df.contains_key(&prop_info.id) {
                match &output.df[&prop_info.id].data {
                    Some(VarVec::F32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::I32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U64(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::Bool(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::String(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name.clone());
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::StringVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U64Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::XYZVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U32Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U8Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        let py_list = pyo3::types::PyList::empty(py);
                        for opt in data {
                            match opt {
                                Some(bytes) => {
                                    py_list.append(pyo3::types::PyBytes::new(py, &bytes))?;
                                }
                                None => {
                                    py_list.append(py.None())?;
                                }
                            }
                        }
                        all_pyobjects.push(py_list.into_py_any(py)?);
                    }
                    Some(VarVec::BoolVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::VecXYZList(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    _ => {}
                }
            }
        }
        let mut columns: Vec<(String, Py<PyAny>)> = df_column_names_arrow
            .iter()
            .cloned()
            .zip(all_series)
            .collect();
        columns.extend(df_column_names_py.iter().cloned().zip(all_pyobjects));
        let mut column_order: Vec<String> = df_column_names_py.iter().rev().cloned().collect();
        column_order.extend(df_column_names_arrow);
        native_columns(py, columns, column_order)
    }

    /// Parse sparse smoke-voxel and inferno-cell state changes in one demo pass.
    ///
    /// Unlike calling ``parse_grenades`` and ``parse_infernos`` separately, this
    /// filters non-smoke projectiles before output and copies large voxel buffers
    /// only when ``m_nVoxelUpdate`` changes.
    #[pyo3(signature = (*, extra=None))]
    pub fn parse_utility_effects(
        &self,
        py: Python<'_>,
        extra: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let wanted_other_props = extra.unwrap_or_else(|| {
            vec![
                "m_firePositions".to_string(),
                "m_fireParentPositions".to_string(),
                "m_bFireIsBurning".to_string(),
                "m_fireCount".to_string(),
                "m_nFireEffectTickBegin".to_string(),
                "m_nFireLifetime".to_string(),
                "m_VoxelFrameData".to_string(),
                "m_nVoxelFrameDataSize".to_string(),
                "m_nVoxelUpdate".to_string(),
                "m_vSmokeDetonationPos".to_string(),
                "m_bDidSmokeEffect".to_string(),
                "m_nSmokeEffectTickBegin".to_string(),
            ]
        });
        let real_other_props = match rm_user_friendly_names(&wanted_other_props) {
            Ok(real_props) => real_props,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };
        let mut real_name_to_og_name = AHashMap::default();
        for (real_name, user_friendly_name) in real_other_props.iter().zip(&wanted_other_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }
        let settings = ParserInputs {
            real_name_to_og_name,
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: real_other_props,
            wanted_events: vec![],
            wanted_prop_states: AHashMap::default(),
            parse_ents: true,
            wanted_ticks: vec![],
            parse_projectiles: true,
            parse_grenades: true,
            parse_infernos: true,
            only_header: false,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        demo_output_dataframe(py, &output)
    }

    /// Collect CInferno fire-cell state across ticks.
    ///
    /// Returns columns similar to ``parse_grenades`` plus requested fire props
    /// such as ``m_firePositions``, ``m_bFireIsBurning``, ``m_fireCount``.
    #[pyo3(signature = (*, extra=None))]
    pub fn parse_infernos(
        &self,
        py: Python<'_>,
        extra: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let wanted_other_props = extra.unwrap_or_else(|| {
            vec![
                "m_fireCount".to_string(),
                "m_firePositions".to_string(),
                "m_bFireIsBurning".to_string(),
                "m_nFireEffectTickBegin".to_string(),
                "m_nFireLifetime".to_string(),
                "m_fireParentPositions".to_string(),
            ]
        });
        let real_other_props = match rm_user_friendly_names(&wanted_other_props) {
            Ok(real_props) => real_props,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };
        let mut real_name_to_og_name = AHashMap::default();
        for (real_name, user_friendly_name) in real_other_props.iter().zip(&wanted_other_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }
        let settings = ParserInputs {
            real_name_to_og_name,
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: real_other_props,
            wanted_events: vec![],
            wanted_prop_states: AHashMap::default(),
            parse_ents: true,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: true,
            only_header: false,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let mut all_series = vec![];
        let mut all_pyobjects = vec![];
        let prop_infos = output.prop_controller.prop_infos;
        let mut df_column_names_arrow = vec![];
        let mut df_column_names_py = vec![];

        for prop_info in prop_infos {
            if output.df.contains_key(&prop_info.id) {
                match &output.df[&prop_info.id].data {
                    Some(VarVec::F32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::I32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U64(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::Bool(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::String(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name.clone());
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::StringVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U64Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::XYZVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U32Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U8Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        let py_list = pyo3::types::PyList::empty(py);
                        for opt in data {
                            match opt {
                                Some(bytes) => {
                                    py_list.append(pyo3::types::PyBytes::new(py, &bytes))?;
                                }
                                None => {
                                    py_list.append(py.None())?;
                                }
                            }
                        }
                        all_pyobjects.push(py_list.into_py_any(py)?);
                    }
                    Some(VarVec::BoolVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::VecXYZList(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    _ => {}
                }
            }
        }
        let mut columns: Vec<(String, Py<PyAny>)> = df_column_names_arrow
            .iter()
            .cloned()
            .zip(all_series)
            .collect();
        columns.extend(df_column_names_py.iter().cloned().zip(all_pyobjects));
        let mut column_order: Vec<String> = df_column_names_py.iter().rev().cloned().collect();
        column_order.extend(df_column_names_arrow);
        native_columns(py, columns, column_order)
    }

    pub fn parse_player_info(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let settings = ParserInputs {
            real_name_to_og_name: AHashMap::default(),
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: vec![],
            wanted_prop_states: AHashMap::default(),
            wanted_events: vec![],
            parse_ents: false,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let steamids: Vec<Option<u64>> = output.player_md.iter().map(|p| p.steamid).collect();
        let team_numbers: Vec<Option<i32>> =
            output.player_md.iter().map(|p| p.team_number).collect();
        let names: Vec<Option<String>> = output.player_md.iter().map(|p| p.name.clone()).collect();

        // SoA form
        native_columns(
            py,
            vec![
                ("steamid".to_string(), steamids.into_py_any(py)?),
                ("name".to_string(), names.into_py_any(py)?),
                ("team_number".to_string(), team_numbers.into_py_any(py)?),
            ],
            vec![
                "steamid".to_string(),
                "name".to_string(),
                "team_number".to_string(),
            ],
        )
    }
    pub fn parse_item_drops(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let settings = ParserInputs {
            real_name_to_og_name: AHashMap::default(),
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: vec![],
            wanted_prop_states: AHashMap::default(),
            wanted_events: vec![],
            parse_ents: false,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let def_index: Vec<Option<u32>> = output.item_drops.iter().map(|x| x.def_index).collect();
        let account_id: Vec<Option<u32>> = output.item_drops.iter().map(|x| x.account_id).collect();
        let dropreason: Vec<Option<u32>> = output.item_drops.iter().map(|x| x.dropreason).collect();
        let inventory: Vec<Option<u32>> = output.item_drops.iter().map(|x| x.inventory).collect();
        let item_id: Vec<Option<u64>> = output.item_drops.iter().map(|x| x.item_id).collect();
        let paint_index: Vec<Option<u32>> =
            output.item_drops.iter().map(|x| x.paint_index).collect();
        let paint_seed: Vec<Option<u32>> = output.item_drops.iter().map(|x| x.paint_seed).collect();
        let paint_wear: Vec<Option<u32>> = output.item_drops.iter().map(|x| x.paint_wear).collect();
        let custom_name: Vec<Option<String>> = output
            .item_drops
            .iter()
            .map(|x| x.custom_name.clone())
            .collect();
        let names = [
            "account_id",
            "def_index",
            "dropreason",
            "inventory",
            "item_id",
            "paint_index",
            "paint_seed",
            "paint_wear",
            "custom_name",
        ];
        native_columns(
            py,
            vec![
                (names[0].to_string(), account_id.into_py_any(py)?),
                (names[1].to_string(), def_index.into_py_any(py)?),
                (names[2].to_string(), dropreason.into_py_any(py)?),
                (names[3].to_string(), inventory.into_py_any(py)?),
                (names[4].to_string(), item_id.into_py_any(py)?),
                (names[5].to_string(), paint_index.into_py_any(py)?),
                (names[6].to_string(), paint_seed.into_py_any(py)?),
                (names[7].to_string(), paint_wear.into_py_any(py)?),
                (names[8].to_string(), custom_name.into_py_any(py)?),
            ],
            names.iter().map(|name| (*name).to_string()).collect(),
        )
    }
    pub fn parse_skins(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let settings = ParserInputs {
            real_name_to_og_name: AHashMap::default(),
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: vec![],
            wanted_prop_states: AHashMap::default(),
            wanted_events: vec![],
            parse_ents: false,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };

        let def_idx_vec: Vec<Option<u32>> = output.skins.iter().map(|s| s.def_index).collect();
        let item_id: Vec<Option<u64>> = output.skins.iter().map(|s| s.item_id).collect();
        let paint_index: Vec<Option<u32>> = output.skins.iter().map(|s| s.paint_index).collect();
        let paint_seed: Vec<Option<u32>> = output.skins.iter().map(|s| s.paint_seed).collect();
        let paint_wear: Vec<Option<u32>> = output.skins.iter().map(|s| s.paint_wear).collect();
        let steamid: Vec<Option<u64>> = output.skins.iter().map(|s| s.steamid).collect();
        let custom_name: Vec<Option<String>> =
            output.skins.iter().map(|s| s.custom_name.clone()).collect();

        let names = [
            "def_index",
            "item_id",
            "paint_index",
            "paint_seed",
            "paint_wear",
            "custom_name",
            "steamid",
        ];
        native_columns(
            py,
            vec![
                (names[0].to_string(), def_idx_vec.into_py_any(py)?),
                (names[1].to_string(), item_id.into_py_any(py)?),
                (names[2].to_string(), paint_index.into_py_any(py)?),
                (names[3].to_string(), paint_seed.into_py_any(py)?),
                (names[4].to_string(), paint_wear.into_py_any(py)?),
                (names[5].to_string(), custom_name.into_py_any(py)?),
                (names[6].to_string(), steamid.into_py_any(py)?),
            ],
            names.iter().map(|name| (*name).to_string()).collect(),
        )
    }

    #[pyo3(signature = (event_name, *, player=None, other=None))]
    pub fn parse_event(
        &self,
        py: Python<'_>,
        event_name: String,
        player: Option<Vec<String>>,
        other: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let wanted_player_props = player.unwrap_or_default();
        let wanted_other_props = other.unwrap_or_default();

        let real_player_props = rm_user_friendly_names(&wanted_player_props);
        let real_other_props = rm_user_friendly_names(&wanted_other_props);

        let real_player_props = match real_player_props {
            Ok(real_props) => real_props,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };
        let real_other_props = match real_other_props {
            Ok(real_props) => real_props,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };

        let mut real_name_to_og_name = AHashMap::default();
        for (real_name, user_friendly_name) in real_player_props.iter().zip(&wanted_player_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }
        for (real_name, user_friendly_name) in real_other_props.iter().zip(&wanted_other_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }

        let settings = ParserInputs {
            real_name_to_og_name,
            wanted_players: vec![],
            wanted_player_props: real_player_props,
            wanted_other_props: real_other_props,
            wanted_events: vec![event_name],
            wanted_prop_states: AHashMap::default(),
            parse_ents: true,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let event_series = match series_from_event(&output.game_events, py) {
            Ok(ser) => ser,
            Err(_e) => return Ok(PyList::empty(py).into()),
        };
        Ok(event_series)
    }

    #[pyo3(signature = (event_name, *, player=None, other=None))]
    pub fn parse_events(
        &self,
        py: Python<'_>,
        event_name: Vec<String>,
        player: Option<Vec<String>>,
        other: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let wanted_player_props = player.unwrap_or_default();
        let wanted_other_props = other.unwrap_or_default();

        let real_player_props = rm_user_friendly_names(&wanted_player_props);
        let real_other_props = rm_user_friendly_names(&wanted_other_props);

        let real_player_props = match real_player_props {
            Ok(real_props) => real_props,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };
        let real_other_props = match real_other_props {
            Ok(real_props) => real_props,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };

        let mut real_name_to_og_name = AHashMap::default();
        for (real_name, user_friendly_name) in real_player_props.iter().zip(&wanted_player_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }
        for (real_name, user_friendly_name) in real_other_props.iter().zip(&wanted_other_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }

        let settings = ParserInputs {
            real_name_to_og_name,
            wanted_players: vec![],
            wanted_player_props: real_player_props,
            wanted_other_props: real_other_props,
            wanted_events: event_name,
            wanted_prop_states: AHashMap::default(),
            parse_ents: true,
            wanted_ticks: vec![],
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &self.huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let event_series = match series_from_multiple_events(&output.game_events, py) {
            Ok(ser) => ser,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        Ok(event_series)
    }
    pub fn parse_voice(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let settings = ParserInputs {
            wanted_players: vec![],
            wanted_player_props: vec![],
            wanted_other_props: vec![],
            wanted_prop_states: AHashMap::default(),
            wanted_events: vec![],
            wanted_ticks: vec![],
            real_name_to_og_name: AHashMap::default(),
            parse_ents: false,
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: false,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &vec![],
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(PyValueError::new_err(format!("{e}"))),
        };
        let mut hm: Vec<Bound<'_, PyDict>> = vec![];

        for (tick, packet) in output.voice_data {
            if let Some(data) = &packet.audio {
                let d = PyDict::new(py);
                let bytes = PyBytes::new(py, data.voice_data());
                d.set_item("tick", tick)?;
                d.set_item("steamid", packet.xuid())?;
                d.set_item("bytes", bytes)?;
                hm.push(d);
            }
        }
        hm.into_py_any(py)
    }

    /// Parse all requested replay ticks once and write one Parquet row group per round.
    #[pyo3(signature = (output_path, wanted_props, ticks, round_numbers))]
    pub fn write_replay_parquet(
        &self,
        py: Python<'_>,
        output_path: String,
        wanted_props: Vec<String>,
        ticks: Vec<i32>,
        round_numbers: Vec<i32>,
    ) -> PyResult<Py<PyAny>> {
        if ticks.is_empty() || ticks.len() != round_numbers.len() {
            return Err(PyValueError::new_err(
                "ticks and round_numbers must be non-empty lists with identical lengths",
            ));
        }
        let real_props = rm_user_friendly_names(&wanted_props)
            .map_err(|error| Exception::new_err(format!("{error}")))?;
        let arc_huf = Arc::new(&self.huf);
        let mut real_name_to_og_name = AHashMap::default();
        for (real_name, user_friendly_name) in real_props.iter().zip(&wanted_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }
        let settings = ParserInputs {
            real_name_to_og_name,
            wanted_players: vec![],
            wanted_player_props: real_props,
            wanted_other_props: vec![],
            wanted_events: vec![],
            wanted_prop_states: AHashMap::default(),
            parse_ents: true,
            wanted_ticks: ticks.clone(),
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &arc_huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = parser
            .parse_demo(&self.mmap)
            .map_err(|error| Exception::new_err(format!("{error}")))?;

        let tick_to_round: AHashMap<i32, i32> = ticks.into_iter().zip(round_numbers).collect();
        let tick_values = match output
            .df
            .get(&TICK_ID)
            .and_then(|column| column.data.as_ref())
        {
            Some(VarVec::I32(values)) => values,
            _ => {
                return Err(Exception::new_err(
                    "replay parse did not return an int32 tick column",
                ))
            }
        };
        let mut indices_by_round: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (index, tick) in tick_values.iter().enumerate() {
            if let Some(round_number) = tick.and_then(|value| tick_to_round.get(&value).copied()) {
                indices_by_round
                    .entry(round_number)
                    .or_default()
                    .push(index);
            }
        }
        if indices_by_round.is_empty() {
            return Err(Exception::new_err(
                "replay parse returned no rows for requested ticks",
            ));
        }

        let properties = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .set_dictionary_enabled(true)
            .build();
        let replay_columns: Vec<(String, &VarVec)> = output
            .prop_controller
            .prop_infos
            .iter()
            .filter_map(|prop_info| {
                output
                    .df
                    .get(&prop_info.id)
                    .and_then(|column| column.data.as_ref())
                    .map(|data| (prop_info.prop_friendly_name.clone(), data))
            })
            .collect();
        let mut fields = vec![Arc::new(
            ParquetType::primitive_type_builder("round_number", PhysicalType::INT32)
                .with_repetition(Repetition::REQUIRED)
                .build()
                .map_err(|error| {
                    Exception::new_err(format!("build replay round schema failed: {error}"))
                })?,
        )];
        for (name, data) in &replay_columns {
            fields.push(Arc::new(
                replay_parquet_field(name, data).map_err(Exception::new_err)?,
            ));
        }
        let schema = Arc::new(
            ParquetType::group_type_builder("replay")
                .with_fields(fields)
                .build()
                .map_err(|error| {
                    Exception::new_err(format!("build replay parquet schema failed: {error}"))
                })?,
        );
        let file = File::create(&output_path).map_err(|error| {
            Exception::new_err(format!("create replay parquet failed: {error}"))
        })?;
        let mut writer =
            SerializedFileWriter::new(file, schema, Arc::new(properties)).map_err(|error| {
                Exception::new_err(format!("open replay parquet writer failed: {error}"))
            })?;
        let mut row_groups: Vec<Bound<'_, PyDict>> = vec![];

        for (row_group_index, (round_number, indices)) in indices_by_round.iter().enumerate() {
            let mut row_group_writer = writer.next_row_group().map_err(|error| {
                Exception::new_err(format!("open replay row group failed: {error}"))
            })?;
            let mut round_column = row_group_writer
                .next_column()
                .map_err(|error| {
                    Exception::new_err(format!("open replay round column failed: {error}"))
                })?
                .ok_or_else(|| Exception::new_err("missing replay round column writer"))?;
            round_column
                .typed::<Int32Type>()
                .write_batch(&vec![*round_number; indices.len()], None, None)
                .map_err(|error| {
                    Exception::new_err(format!("write replay round column failed: {error}"))
                })?;
            round_column.close().map_err(|error| {
                Exception::new_err(format!("close replay round column failed: {error}"))
            })?;

            for (name, data) in &replay_columns {
                let mut column_writer = row_group_writer
                    .next_column()
                    .map_err(|error| {
                        Exception::new_err(format!(
                            "open replay parquet column {name} failed: {error}"
                        ))
                    })?
                    .ok_or_else(|| {
                        Exception::new_err(format!(
                            "missing replay parquet column writer for {name}"
                        ))
                    })?;
                replay_parquet_write_column(&mut column_writer, data, indices).map_err(
                    |error| {
                        Exception::new_err(format!(
                            "write replay parquet column {name} failed: {error}"
                        ))
                    },
                )?;
                column_writer.close().map_err(|error| {
                    Exception::new_err(format!(
                        "close replay parquet column {name} failed: {error}"
                    ))
                })?;
            }
            if row_group_writer
                .next_column()
                .map_err(|error| {
                    Exception::new_err(format!("finish replay row group failed: {error}"))
                })?
                .is_some()
            {
                return Err(Exception::new_err(
                    "replay parquet schema has an unexpected extra column",
                ));
            }
            row_group_writer.close().map_err(|error| {
                Exception::new_err(format!("close replay row group failed: {error}"))
            })?;

            let meta = PyDict::new(py);
            meta.set_item("round_number", round_number)?;
            meta.set_item("row_group", row_group_index)?;
            meta.set_item("rows", indices.len())?;
            row_groups.push(meta);
        }
        let file_metadata = writer
            .close()
            .map_err(|error| Exception::new_err(format!("close replay parquet failed: {error}")))?;
        let result = PyDict::new(py);
        result.set_item("row_groups", row_groups)?;
        result.set_item("rows", tick_values.len())?;
        result.set_item("parquet_rows", file_metadata.file_metadata().num_rows())?;
        Ok(result.into_py_any(py)?)
    }

    /// Decode a cumulative CS2 smoke journal and project every geometry change.
    #[staticmethod]
    #[pyo3(signature = (data, declared_size, detonation_pos, max_seq=None))]
    pub fn decode_smoke_voxel_journal(
        py: Python<'_>,
        data: Vec<u8>,
        declared_size: usize,
        detonation_pos: Vec<f64>,
        max_seq: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        if detonation_pos.len() < 3 {
            return Err(PyValueError::new_err("detonation_pos must contain x, y, z"));
        }
        let origin = [detonation_pos[0], detonation_pos[1], detonation_pos[2]];
        let limit = max_seq.map(|value| value.min(u32::from(u16::MAX)) as u16);
        let samples = py
            .detach(move || decode_smoke_projection_samples(&data, declared_size, origin, limit))
            .map_err(PyValueError::new_err)?;
        let result = PyList::empty(py);
        for sample in samples {
            let item = PyDict::new(py);
            item.set_item("seq", sample.seq)?;
            item.set_item("phase", sample.phase)?;
            item.set_item("voxel_count", sample.voxel_count)?;
            item.set_item("cell_size", SMOKE_VOXEL_SIZE)?;
            item.set_item("cells", sample.cells)?;
            result.append(item)?;
        }
        result.into_py_any(py)
    }

    /// Read one replay Parquet row group without requiring PyArrow in Python.
    #[staticmethod]
    pub fn read_replay_parquet_round(
        py: Python<'_>,
        parquet_path: String,
        row_group: usize,
    ) -> PyResult<Py<PyAny>> {
        let file = File::open(&parquet_path)
            .map_err(|error| Exception::new_err(format!("open replay parquet failed: {error}")))?;
        let reader = SerializedFileReader::new(file).map_err(|error| {
            Exception::new_err(format!("read replay parquet metadata failed: {error}"))
        })?;
        if row_group >= reader.num_row_groups() {
            return Err(PyValueError::new_err(format!(
                "row_group {row_group} is out of range"
            )));
        }
        let row_group_reader = reader.get_row_group(row_group).map_err(|error| {
            Exception::new_err(format!("open replay row group failed: {error}"))
        })?;
        let rows: Result<Vec<parquet::record::Row>, _> = row_group_reader
            .get_row_iter(None)
            .map_err(|error| {
                Exception::new_err(format!("open replay row iterator failed: {error}"))
            })?
            .collect();
        replay_parquet_dataframe(
            py,
            rows.map_err(|error| {
                Exception::new_err(format!("read replay row group failed: {error}"))
            })?,
        )
    }

    /// Read one replay row group into the compact columnar binary protocol.
    ///
    /// The returned bytes are ready for direct HTTP transfer into JavaScript
    /// TypedArrays. No pandas frame or Python row dictionaries are created.
    #[staticmethod]
    #[pyo3(signature = (parquet_path, row_group, sample_ticks, metadata_json))]
    pub fn read_replay_parquet_round_binary(
        py: Python<'_>,
        parquet_path: String,
        row_group: usize,
        sample_ticks: Vec<i32>,
        metadata_json: String,
    ) -> PyResult<Py<PyAny>> {
        let packet = py
            .detach(move || {
                replay_parquet_binary_packet(&parquet_path, row_group, sample_ticks, &metadata_json)
            })
            .map_err(Exception::new_err)?;
        Ok(PyBytes::new(py, &packet).into_py_any(py)?)
    }

    #[pyo3(signature = (wanted_props, *, players=None, ticks=None, prop_states=None))]
    pub fn parse_ticks(
        &self,
        py: Python,
        wanted_props: Vec<String>,
        players: Option<Vec<u64>>,
        ticks: Option<Vec<i32>>,
        prop_states: Option<Vec<WantedPropState>>,
    ) -> PyResult<Py<PyAny>> {
        let wanted_players = players.unwrap_or_default();
        let wanted_ticks = ticks.unwrap_or_default();
        let wanted_prop_states = prop_states
            .unwrap_or_default()
            .into_iter()
            .map(|prop| (prop.prop, prop.state.0))
            .collect();

        let real_props = rm_user_friendly_names(&wanted_props);
        let real_wanted_prop_states = rm_map_user_friendly_names(&wanted_prop_states);

        let real_props = match real_props {
            Ok(real_props) => real_props,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let real_wanted_prop_states = match real_wanted_prop_states {
            Ok(real_wanted_prop_states) => real_wanted_prop_states,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };

        let arc_huf = Arc::new(&self.huf);
        let mut real_name_to_og_name = AHashMap::default();
        for (real_name, user_friendly_name) in real_props.iter().zip(&wanted_props) {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }
        for (real_name, user_friendly_name) in real_wanted_prop_states
            .keys()
            .zip(wanted_prop_states.keys())
        {
            real_name_to_og_name.insert(real_name.clone(), user_friendly_name.clone());
        }

        let settings = ParserInputs {
            real_name_to_og_name,
            wanted_players,
            wanted_player_props: real_props,
            wanted_other_props: vec![],
            wanted_events: vec![],
            wanted_prop_states: real_wanted_prop_states,
            parse_ents: true,
            wanted_ticks,
            parse_projectiles: false,
            parse_grenades: false,
            parse_infernos: false,
            only_header: true,
            list_props: false,
            only_convars: false,
            huffman_lookup_table: &arc_huf,
            order_by_steamid: false,
            fallback_bytes: None,
        };
        let mut parser = Parser::new(settings, parser::parse_demo::ParsingMode::Normal);
        let output = match parser.parse_demo(&self.mmap) {
            Ok(output) => output,
            Err(e) => return Err(Exception::new_err(format!("{e}"))),
        };
        let mut all_series = vec![];
        let mut all_pyobjects = vec![];
        let prop_infos = output.prop_controller.prop_infos;
        let mut df_column_names_arrow = vec![];
        let mut df_column_names_py = vec![];

        for prop_info in prop_infos {
            if output.df.contains_key(&prop_info.id) {
                match &output.df[&prop_info.id].data {
                    Some(VarVec::F32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::I32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U64(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U32(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::Bool(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name);
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::String(data)) => {
                        df_column_names_arrow.push(prop_info.prop_friendly_name.clone());
                        all_series.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::StringVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U64Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::XYZVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U32Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::U8Vec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        let py_list = pyo3::types::PyList::empty(py);
                        for opt in data {
                            match opt {
                                Some(bytes) => {
                                    py_list.append(pyo3::types::PyBytes::new(py, &bytes))?;
                                }
                                None => {
                                    py_list.append(py.None())?;
                                }
                            }
                        }
                        all_pyobjects.push(py_list.into_py_any(py)?);
                    }
                    Some(VarVec::BoolVec(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }
                    Some(VarVec::VecXYZList(data)) => {
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(data.into_py_any(py)?);
                    }

                    Some(VarVec::Stickers(data)) => {
                        let mut dicts = vec![];
                        for weapon in data {
                            let mut v = vec![];
                            for sticker in weapon {
                                let dict = PyDict::new(py);
                                dict.set_item("id", sticker.id)?;
                                dict.set_item("name", sticker.name.clone())?;
                                dict.set_item("wear", sticker.wear)?;
                                dict.set_item("x", sticker.x)?;
                                dict.set_item("y", sticker.y)?;
                                v.push(dict);
                            }
                            dicts.push(v);
                        }
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(dicts.into_py_any(py)?);
                    }

                    Some(VarVec::InputHistory(data)) => {
                        let mut dicts = vec![];
                        for input in data {
                            let mut v = vec![];
                            for sticker in input {
                                let dict = PyDict::new(py);
                                dict.set_item("x", sticker.x)?;
                                dict.set_item("y", sticker.y)?;
                                dict.set_item("z", sticker.z)?;
                                dict.set_item("render_tick_count", sticker.render_tick_count)?;
                                dict.set_item(
                                    "render_tick_fraction",
                                    sticker.render_tick_fraction,
                                )?;
                                dict.set_item("player_tick_count", sticker.player_tick_count)?;
                                dict.set_item(
                                    "player_tick_fraction",
                                    sticker.player_tick_fraction,
                                )?;
                                v.push(dict);
                            }
                            dicts.push(v);
                        }
                        df_column_names_py.push(prop_info.prop_friendly_name);
                        all_pyobjects.push(dicts.into_py_any(py)?);
                    }
                    _ => {}
                }
            }
        }
        let mut columns: Vec<(String, Py<PyAny>)> = df_column_names_arrow
            .iter()
            .cloned()
            .zip(all_series)
            .collect();
        columns.extend(df_column_names_py.iter().cloned().zip(all_pyobjects));
        let mut column_order: Vec<String> = df_column_names_py.iter().rev().cloned().collect();
        column_order.extend(df_column_names_arrow);
        native_columns(py, columns, column_order)
    }
}

#[pyclass]
struct DemoParser {
    mmap: Mmap,
    huf: Vec<(u8, u8)>,
}

pub fn series_from_multiple_events(events: &[GameEvent], py: Python) -> PyResult<Py<PyAny>> {
    let per_ge = events.iter().into_group_map_by(|x| x.name.clone());
    let mut vv = vec![];
    for (k, v) in per_ge {
        let pairs: Vec<EventField> = v.iter().flat_map(|x| x.fields.clone()).collect();
        let per_key_name = pairs.iter().into_group_map_by(|x| &x.name);

        let mut columns = vec![];
        let mut rows = 0;

        for (name, vals) in per_key_name {
            rows = vals.len().max(rows);
            match column_from_pairs(&vals, name, py)
                .map_err(|error| PyValueError::new_err(error.to_string()))?
            {
                DataFrameColumn::Pyany(p) | DataFrameColumn::Series(p) => {
                    columns.push((name.to_string(), p));
                }
            };
        }

        if rows != 0 {
            let mut column_order: Vec<String> =
                columns.iter().map(|(name, _)| name.clone()).collect();
            column_order.sort();
            let dfp = native_columns(py, columns, column_order)?;
            vv.push((k, dfp));
        }
    }
    Ok(vv.into_py_any(py).unwrap())
}

pub enum DataFrameColumn {
    Series(pyo3::Py<PyAny>),
    Pyany(pyo3::Py<PyAny>),
}

pub fn series_from_event(events: &[GameEvent], py: Python) -> PyResult<Py<PyAny>> {
    let pairs: Vec<EventField> = events.iter().flat_map(|x| x.fields.clone()).collect();
    let per_key_name = pairs.iter().into_group_map_by(|x| &x.name);

    let mut columns = vec![];
    let mut rows = 0;

    for (name, vals) in per_key_name {
        rows = vals.len().max(rows);
        match column_from_pairs(&vals, name, py)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
        {
            DataFrameColumn::Pyany(p) | DataFrameColumn::Series(p) => {
                columns.push((name.to_string(), p));
            }
        };
    }

    if rows == 0 {
        return Err(PyValueError::new_err(DemoParserError::NoEvents.to_string()));
    }
    let mut column_order: Vec<String> = columns.iter().map(|(name, _)| name.clone()).collect();
    column_order.sort();
    let dfp = native_columns(py, columns, column_order)?;
    Ok(dfp)
}
fn to_f32_series(pairs: &Vec<&EventField>, py: Python<'_>) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::F32(val)) => v.push(Some(*val)),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Series(v.into_py_any(py).unwrap())
}
fn to_u32_series(pairs: &Vec<&EventField>, py: Python<'_>) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::U32(val)) => v.push(Some(*val)),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Series(v.into_py_any(py).unwrap())
}
fn to_i32_series(pairs: &Vec<&EventField>, py: Python<'_>) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::I32(val)) => v.push(Some(*val)),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Series(v.into_py_any(py).unwrap())
}
fn to_u64_series(pairs: &Vec<&EventField>, py: Python<'_>) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::U64(val)) => v.push(Some(*val)),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Series(v.into_py_any(py).unwrap())
}
fn to_py_string_col(pairs: &Vec<&EventField>, _name: &str, py: Python) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::StringVec(val)) => v.push(Some(val.clone())),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Pyany(v.into_py_any(py).unwrap())
}
fn to_py_u64_col(pairs: &Vec<&EventField>, _name: &str, py: Python) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::U64Vec(val)) => v.push(Some(val.clone())),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Pyany(v.into_py_any(py).unwrap())
}
fn to_py_u32_col(pairs: &Vec<&EventField>, _name: &str, py: Python) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::U32Vec(val)) => v.push(Some(val.clone())),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Pyany(v.into_py_any(py).unwrap())
}
fn to_string_series(pairs: &Vec<&EventField>, py: Python<'_>) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::String(val)) => v.push(Some(val.to_owned())),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Series(v.into_py_any(py).unwrap())
}

fn to_bool_series(pairs: &Vec<&EventField>, py: Python<'_>) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::Bool(val)) => v.push(Some(val.to_owned())),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Series(v.into_py_any(py).unwrap())
}
fn to_py_xyz_col(pairs: &Vec<&EventField>, _name: &str, py: Python) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::VecXYZ(val)) => v.push(Some(*val)),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Pyany(v.into_py_any(py).unwrap())
}
fn to_py_xy_col(pairs: &Vec<&EventField>, _name: &str, py: Python) -> DataFrameColumn {
    let mut v = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::VecXY(val)) => v.push(Some(*val)),
            _ => v.push(None),
        }
    }
    DataFrameColumn::Pyany(v.into_py_any(py).unwrap())
}
fn to_py_sticker_col(pairs: &Vec<&EventField>, _name: &str, py: Python) -> DataFrameColumn {
    let mut v: Vec<Vec<_>> = vec![];
    for pair in pairs {
        match &pair.data {
            Some(Variant::Stickers(weapon)) => {
                let mut vv = vec![];
                for sticker in weapon {
                    let dict = PyDict::new(py);
                    let _ = dict.set_item("id", sticker.id);
                    let _ = dict.set_item("name", sticker.name.clone());
                    let _ = dict.set_item("wear", sticker.wear);
                    let _ = dict.set_item("x", sticker.x);
                    let _ = dict.set_item("y", sticker.y);
                    vv.push(dict);
                }
                v.push(vv);
            }
            _ => v.push(vec![]),
        }
    }
    DataFrameColumn::Pyany(v.into_py_any(py).unwrap())
}

fn to_null_series(pairs: &Vec<&EventField>, py: Python<'_>) -> DataFrameColumn {
    // All series are null can pick any type
    let mut v: Vec<Option<i32>> = vec![];
    for _ in pairs {
        v.push(None);
    }
    DataFrameColumn::Series(v.into_py_any(py).unwrap())
}

pub fn column_from_pairs(
    pairs: &Vec<&EventField>,
    name: &str,
    py: Python,
) -> Result<DataFrameColumn, DemoParserError> {
    let field_type = find_type_of_vals(pairs)?;

    let s = match field_type {
        None => to_null_series(pairs, py),
        Some(Variant::Bool(_)) => to_bool_series(pairs, py),
        Some(Variant::F32(_)) => to_f32_series(pairs, py),
        Some(Variant::U32(_)) => to_u32_series(pairs, py),
        Some(Variant::I32(_)) => to_i32_series(pairs, py),
        Some(Variant::U64(_)) => to_u64_series(pairs, py),
        Some(Variant::String(_)) => to_string_series(pairs, py),
        Some(Variant::StringVec(_)) => to_py_string_col(pairs, name, py),
        Some(Variant::U64Vec(_)) => to_py_u64_col(pairs, name, py),
        Some(Variant::U32Vec(_)) => to_py_u32_col(pairs, name, py),
        Some(Variant::VecXYZ(_)) => to_py_xyz_col(pairs, name, py),
        Some(Variant::VecXY(_)) => to_py_xy_col(pairs, name, py),
        Some(Variant::Stickers(_)) => to_py_sticker_col(pairs, name, py),
        _ => panic!("unkown ge key: {field_type:?}"),
    };
    Ok(s)
}

fn find_type_of_vals(pairs: &Vec<&EventField>) -> Result<Option<Variant>, DemoParserError> {
    // Need to find the correct type for outgoing series,
    let mut all_types = vec![];
    for pair in pairs {
        all_types.push(match &pair.data {
            Some(Variant::Bool(v)) => Some(Variant::Bool(*v)),
            Some(Variant::I32(v)) => Some(Variant::I32(*v)),
            Some(Variant::F32(v)) => Some(Variant::F32(*v)),
            Some(Variant::String(s)) => Some(Variant::String(s.clone())),
            Some(Variant::U64(u)) => Some(Variant::U64(*u)),
            Some(Variant::U32(u)) => Some(Variant::U32(*u)),
            Some(Variant::StringVec(_u)) => Some(Variant::StringVec(vec![])),
            Some(Variant::U64Vec(_u)) => Some(Variant::U64Vec(vec![])),
            Some(Variant::U32Vec(_u)) => Some(Variant::U64Vec(vec![])),
            Some(Variant::Stickers(_u)) => Some(Variant::Stickers(vec![])),
            Some(Variant::VecXYZ(_u)) => Some(Variant::VecXYZ([0.0; 3])),
            Some(Variant::VecXY(_u)) => Some(Variant::VecXY([0.0; 2])),
            None => None,
            _ => {
                return Err(DemoParserError::UnknownGameEventVariant(pair.name.clone()));
            }
        });
    }
    for t in &all_types {
        if t.is_some() {
            return Ok(t.clone());
        }
    }
    Ok(None)
}

#[pymodule]
fn demoparser2_smoke_parsing(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DemoParser>()?;
    m.add_class::<WantedPropState>()?;
    Ok(())
}
