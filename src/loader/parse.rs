use crate::manifest::{DType, Metadata, ShardIndex, TensorInfo, Value};

const MAX_HEADER_BYTES: usize = 64 << 20;
const MAX_METADATA: usize = 65_535;
const MAX_TENSORS: usize = 65_535;
const MAX_VALUES: usize = 1 << 20;
const MAX_VALUE_STRING: usize = 8 << 20;
const MAX_ARRAY_DEPTH: usize = 8;
const MAX_TENSOR_NAME: usize = 64;
const DEFAULT_ALIGNMENT: usize = 32;

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    values_left: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or("GGUF header offset overflow")?;
        let bytes = self.bytes.get(self.pos..end).ok_or_else(|| {
            format!(
                "truncated GGUF header or header budget exceeded at byte {}",
                self.pos
            )
        })?;
        self.pos = end;
        Ok(bytes)
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], String> {
        // take returned exactly N bytes.
        Ok(self.take(N)?.try_into().expect("fixed length"))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.fixed()?))
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn text(&mut self, limit: usize) -> Result<&'a str, String> {
        let len = self.u64()?;
        let len = bounded_count(len, limit, "GGUF string length")?;
        std::str::from_utf8(self.take(len)?).map_err(|_| "invalid UTF-8 in GGUF string".into())
    }

    fn value(&mut self, ty: u32, depth: usize) -> Result<Value, String> {
        self.values_left = self
            .values_left
            .checked_sub(1)
            .ok_or("GGUF metadata value budget exceeded")?;
        Ok(match ty {
            0 => Value::Uint(u8::from_le_bytes(self.fixed()?).into()),
            1 => Value::Int(i8::from_le_bytes(self.fixed()?).into()),
            2 => Value::Uint(u16::from_le_bytes(self.fixed()?).into()),
            3 => Value::Int(i16::from_le_bytes(self.fixed()?).into()),
            4 => Value::Uint(self.u32()?.into()),
            5 => Value::Int(i32::from_le_bytes(self.fixed()?).into()),
            6 => Value::Float(f32::from_le_bytes(self.fixed()?).into()),
            7 => Value::Bool(match self.fixed::<1>()?[0] {
                0 => false,
                1 => true,
                _ => return Err("invalid GGUF bool (expected 0 or 1)".into()),
            }),
            8 => Value::Text(self.text(MAX_VALUE_STRING)?.to_owned()),
            9 => {
                if depth == MAX_ARRAY_DEPTH {
                    return Err("GGUF array nesting limit exceeded".into());
                }
                let elem_ty = self.u32()?;
                let min_bytes = match elem_ty {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    9 => 12,
                    _ => return Err(format!("unknown GGUF array element type {elem_ty}")),
                };
                let len = self.u64()?;
                let len = bounded_count(
                    len,
                    self.values_left.min(self.remaining() / min_bytes),
                    "GGUF array count",
                )?;
                // Don't reserve an unparsed parent's full count while nested arrays do the same.
                let mut elems = Vec::new();
                for _ in 0..len {
                    elems.push(self.value(elem_ty, depth + 1)?);
                }
                Value::Array(elems)
            }
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.fixed()?)),
            12 => Value::Float(f64::from_le_bytes(self.fixed()?)),
            _ => return Err(format!("unknown GGUF metadata type {ty}")),
        })
    }
}

fn bounded_count(value: u64, max: usize, what: &str) -> Result<usize, String> {
    match usize::try_from(value) {
        Ok(n) if n <= max => Ok(n),
        _ => Err(format!("{what} {value} exceeds limit {max}")),
    }
}

/// Parse a little-endian GGUF v3 shard. Tensor ranges are absolute and half-open:
/// a tensor may end at EOF, and padding and gaps are outside its range.
/// This does not verify a digest, other shards, or the model schema.
pub fn parse_shard(bytes: &[u8]) -> Result<ShardIndex, String> {
    parse_header(bytes, bytes.len() as u64)
}

/// Parse the complete metadata and tensor descriptors in a little-endian GGUF v3
/// prefix. The prefix may omit alignment padding and tensor data. Absolute
/// tensor ranges are checked against `logical_file_len`, not the prefix length.
/// This returns layout only: it neither authenticates any bytes nor makes them
/// available for reading.
pub fn parse_header(header_prefix: &[u8], logical_file_len: u64) -> Result<ShardIndex, String> {
    if header_prefix.len() as u64 > logical_file_len {
        return Err("GGUF header prefix exceeds logical file length".into());
    }
    let mut r = Reader {
        bytes: &header_prefix[..header_prefix.len().min(MAX_HEADER_BYTES)],
        pos: 0,
        values_left: MAX_VALUES,
    };
    if r.fixed::<4>()? != *b"GGUF" {
        return Err("invalid GGUF magic".into());
    }
    let version = r.u32()?;
    if version != 3 {
        return Err(format!(
            "unsupported GGUF version {version}; expected little-endian v3"
        ));
    }
    let n_tensors = r.u64()?;
    let n_kvs = r.u64()?;
    // Even a minimal record takes 33 bytes for a tensor or 14 bytes for a KV.
    let n_tensors = bounded_count(
        n_tensors,
        MAX_TENSORS.min(r.remaining() / 33),
        "GGUF tensor count",
    )?;
    let n_kvs = bounded_count(
        n_kvs,
        MAX_METADATA.min((r.remaining() - n_tensors * 33) / 14),
        "GGUF metadata count",
    )?;

    let mut metadata = Metadata::new();
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..n_kvs {
        let key = r.text(u16::MAX.into())?;
        if key.split('.').any(|part| {
            part.is_empty()
                || !part
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
        }) {
            return Err(format!("invalid GGUF metadata key {key:?}"));
        }
        if metadata.contains_key(key) {
            return Err(format!("duplicate GGUF metadata key {key:?}"));
        }
        let ty = r.u32()?;
        let value = r
            .value(ty, 0)
            .map_err(|e| format!("metadata {key:?}: {e}"))?;
        if key == "general.alignment" {
            alignment = match value {
                Value::Uint(n) if ty == 4 => {
                    usize::try_from(n).map_err(|_| "GGUF alignment does not fit usize")?
                }
                _ => return Err("general.alignment must have GGUF uint32 type".into()),
            };
            if alignment < 8 || !alignment.is_power_of_two() {
                return Err(format!(
                    "invalid GGUF alignment {alignment}; expected a power of two at least 8"
                ));
            }
        }
        metadata.insert(key.to_owned(), value);
    }

    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        tensors.push(tensor(&mut r, alignment)?);
    }
    // Metadata-only split shards may end unaligned, with no data section.
    if tensors.is_empty() {
        return Ok(ShardIndex { metadata, tensors });
    }
    let padding = (alignment - (r.pos % alignment)) % alignment;
    let data = r
        .pos
        .checked_add(padding)
        .ok_or("GGUF data section offset overflow")?;
    if data as u64 > logical_file_len {
        return Err("GGUF data section starts past EOF".into());
    }
    for t in &mut tensors {
        let start = data.checked_add(t.range.start);
        let end = data.checked_add(t.range.end);
        match (start, end) {
            (Some(start), Some(end)) if end as u64 <= logical_file_len => t.range = start..end,
            _ => {
                return Err(format!(
                    "tensor {:?} range overflows or extends past EOF",
                    t.name
                ));
            }
        }
    }

    let mut ordered: Vec<_> = tensors.iter().collect();
    ordered.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    for w in ordered.windows(2) {
        if w[0].name == w[1].name {
            return Err(format!("duplicate GGUF tensor name {:?}", w[0].name));
        }
    }
    ordered.sort_unstable_by_key(|t| t.range.start);
    for w in ordered.windows(2) {
        if w[0].range.end > w[1].range.start {
            return Err(format!(
                "overlapping GGUF tensor ranges {:?} and {:?}",
                w[0].name, w[1].name
            ));
        }
    }
    Ok(ShardIndex { metadata, tensors })
}

fn tensor(r: &mut Reader<'_>, alignment: usize) -> Result<TensorInfo, String> {
    let name = r.text(MAX_TENSOR_NAME)?;
    if name.is_empty() || name.contains('\0') {
        return Err("invalid empty or NUL-containing GGUF tensor name".into());
    }
    let rank = r.u32()?;
    if !(1..=4).contains(&rank) {
        return Err(format!("tensor {name:?} has invalid rank {rank}"));
    }
    let mut shape = Vec::with_capacity(rank as usize);
    let mut elements = 1i64;
    for _ in 0..rank {
        let dim = r.u64()?;
        let signed = i64::try_from(dim).ok().filter(|&n| n > 0);
        elements = signed
            .and_then(|n| elements.checked_mul(n))
            .ok_or_else(|| format!("tensor {name:?} has zero or overflowing shape"))?;
        shape.push(dim);
    }

    let code = r.u32()?;
    let dtype = DType::from_ggml(code)
        .ok_or_else(|| format!("tensor {name:?} has unsupported GGML type {code}"))?;
    let row = dtype.row_bytes(shape[0]).ok_or_else(|| {
        format!(
            "tensor {name:?} has invalid row width {} for GGML type {code}",
            shape[0]
        )
    })?;
    let rows = usize::try_from(elements as u64 / shape[0])
        .map_err(|_| format!("tensor {name:?} row count overflows"))?;
    let size = row
        .checked_mul(rows)
        .ok_or_else(|| format!("tensor {name:?} byte length overflows"))?;
    let offset =
        usize::try_from(r.u64()?).map_err(|_| format!("tensor {name:?} offset overflows"))?;
    if !offset.is_multiple_of(alignment) {
        return Err(format!(
            "tensor {name:?} offset {offset} is not aligned to {alignment}"
        ));
    }
    let end = offset
        .checked_add(size)
        .ok_or_else(|| format!("tensor {name:?} range overflows"))?;
    Ok(TensorInfo {
        name: name.to_owned(),
        shape,
        dtype,
        range: offset..end,
    })
}
