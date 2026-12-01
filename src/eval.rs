//! Explicit-token, target-only numerical qualification entry point (no renderer or sampler).
use daflash::{
    cpu::{QfnCpu, greedy},
    pack::QfnPack,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rows {
    Final,
    All,
}

fn record_row(
    rows: Rows,
    is_last: bool,
    values: &[f32],
    digest: &mut Sha256,
    writer: &mut impl Write,
) -> std::io::Result<()> {
    if rows == Rows::All || is_last {
        for logit in values {
            let bytes = logit.to_le_bytes();
            writer.write_all(&bytes)?;
            digest.update(bytes);
        }
    }
    Ok(())
}

pub fn evaluate(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
) -> Result<(), String> {
    // Refuse to truncate an existing receipt. A short/incomplete dump is never
    // accepted: consumers check the exit code, expected row count and digest.
    let mut writer: Box<dyn Write> = match output {
        Some(path) => Box::new(BufWriter::new(
            File::create_new(path).map_err(|e| e.to_string())?,
        )),
        None => Box::new(std::io::sink()),
    };
    let mut cpu = QfnCpu::new(pack).map_err(|e| e.to_string())?;
    let mut digest = Sha256::new();
    for (i, &id) in ids.iter().enumerate() {
        let logits = cpu.step(id).map_err(|e| e.to_string())?;
        let next = greedy(&logits).ok_or("CPU step returned no finite decision")?;
        record_row(rows, i + 1 == ids.len(), &logits, &mut digest, &mut writer)
            .map_err(|e| e.to_string())?;
        println!(
            "position={} consumed={} logits={} greedy={next}",
            cpu.position(),
            id,
            logits.len()
        );
    }
    writer.flush().map_err(|e| e.to_string())?;
    let scope = if rows == Rows::All { "all" } else { "final" };
    println!("{scope}_logits_f32le_sha256={:x}", digest.finalize());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn per_position_dump_does_not_change_final_only_layout() {
        for mode in [Rows::All, Rows::Final] {
            let mut file = Vec::new();
            let mut hash = Sha256::new();
            record_row(mode, false, &[1.0, -0.5], &mut hash, &mut file).unwrap();
            record_row(mode, true, &[-2.0, 0.25], &mut hash, &mut file).unwrap();
            let all = [1.0f32, -0.5, -2.0, 0.25];
            let expected = if mode == Rows::All {
                &all[..]
            } else {
                &all[2..]
            };
            let expected: Vec<_> = expected.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(file, expected);
            assert_eq!(hash.finalize(), Sha256::digest(expected));
        }
    }
}
