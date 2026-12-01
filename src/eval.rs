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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    Final,
    All,
}

/// Output-head projection policy for one run.
///
/// `Raw` is the production default and the only policy `serve` can reach.
/// `G1Prepared` is the experimental opt-in arm: it binds the checked prepared
/// head and fails instead of falling back to the raw projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    Raw,
    G1Prepared,
}

/// Refuse to truncate an existing receipt. A short/incomplete dump is never
/// accepted: consumers check the exit code, expected row count and digest.
fn output_writer(output: Option<&Path>) -> Result<Box<dyn Write>, String> {
    match output {
        Some(path) => Ok(Box::new(BufWriter::new(
            File::create_new(path).map_err(|e| e.to_string())?,
        ))),
        None => Ok(Box::new(std::io::sink())),
    }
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
    head: Head,
) -> Result<(), String> {
    // DEV-02: bind the actual CPU before the exclusive receipt exists. A failed
    // bind must not leave an empty file at the one output path, so an unstarted
    // candidate stays distinguishable from a started one.
    let mut cpu = match head {
        Head::Raw => QfnCpu::new(pack),
        Head::G1Prepared => QfnCpu::new_with_g1_prepared_head(pack),
    }
    .map_err(|e| e.to_string())?;
    let mut writer = output_writer(output)?;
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

    #[test]
    fn existing_receipt_is_never_truncated() {
        let path =
            std::env::temp_dir().join(format!("daflash-eval-receipt-{}.f32le", std::process::id()));
        let _ = std::fs::remove_file(&path);
        output_writer(Some(&path))
            .unwrap()
            .write_all(&1.0f32.to_le_bytes())
            .unwrap();
        assert!(output_writer(Some(&path)).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), 1.0f32.to_le_bytes());
        std::fs::remove_file(&path).unwrap();
        // No path is a discard sink, not a missing receipt.
        output_writer(None).unwrap().write_all(&[0; 4]).unwrap();
    }
}
