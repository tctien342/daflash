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
    evaluate_inner(
        pack,
        ids,
        rows,
        output,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        None,
    )
}

pub fn evaluate_with_gpu_experts(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
) -> Result<(), String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let cubin = std::env::var_os("DAFLASH_EXPERT_CUBIN")
            .ok_or("--gpu-experts requires DAFLASH_EXPERT_CUBIN")?;
        let session = daflash::gpu_experts::GpuExperts::open(pack, Path::new(&cubin))?;
        evaluate_inner(pack, ids, rows, output, Some(session))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (pack, ids, rows, output);
        Err("--gpu-experts is available only on Linux x86-64".into())
    }
}

enum EvalGraph<'a> {
    Cpu(QfnCpu<'a>),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Qsa(daflash::cpu::GpuQsaEval<'a>),
}

fn evaluate_inner(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))] mut gpu: Option<
        daflash::gpu_experts::GpuExperts<'_>,
    >,
) -> Result<(), String> {
    // Refuse to truncate an existing receipt. A short/incomplete dump is never
    // accepted: consumers check the exit code, expected row count and digest.
    let mut writer: Box<dyn Write> = match output {
        Some(path) => Box::new(BufWriter::new(
            File::create_new(path).map_err(|e| e.to_string())?,
        )),
        None => Box::new(std::io::sink()),
    };
    // Temporary eval-only development seam. Before serving uses GPU QSA,
    // Runtime must replace the environment opt-in with explicit configuration.
    let qsa_image = std::env::var_os("DAFLASH_QSA_CUBIN");
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    if qsa_image.is_some() {
        return Err("GPU QSA eval is available only on Linux x86-64".into());
    }
    let mut graph = match qsa_image {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        Some(cubin) => {
            if gpu.is_some() {
                return Err("GPU QSA eval and --gpu-experts are separate fixtures".into());
            }
            let preset = std::env::var_os("DAFLASH_QSA_KERNEL");
            let preset = match preset.as_deref() {
                None => "ordinary",
                Some(name) => name
                    .to_str()
                    .ok_or("DAFLASH_QSA_KERNEL must be ordinary or online")?,
            };
            EvalGraph::Qsa(daflash::cpu::GpuQsaEval::open(
                pack,
                Path::new(&cubin),
                ids.len(),
                preset,
            )?)
        }
        _ => EvalGraph::Cpu(QfnCpu::new(pack).map_err(|e| e.to_string())?),
    };
    let mut digest = Sha256::new();
    for (i, &id) in ids.iter().enumerate() {
        let (position, logits) = match &mut graph {
            EvalGraph::Cpu(cpu) => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let logits = match gpu.as_mut() {
                    Some(gpu) => cpu.step_with_gpu_experts(id, gpu),
                    None => cpu.step(id),
                };
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                let logits = cpu.step(id);
                (cpu.position(), logits)
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            EvalGraph::Qsa(qsa) => {
                let logits = qsa.step(id);
                (qsa.position(), logits)
            }
        };
        let logits = logits.map_err(|e| e.to_string())?;
        let next = greedy(&logits).ok_or("CPU step returned no finite decision")?;
        record_row(rows, i + 1 == ids.len(), &logits, &mut digest, &mut writer)
            .map_err(|e| e.to_string())?;
        println!(
            "position={} consumed={} logits={} greedy={next}",
            position,
            id,
            logits.len()
        );
    }
    writer.flush().map_err(|e| e.to_string())?;
    let scope = if rows == Rows::All { "all" } else { "final" };
    println!("{scope}_logits_f32le_sha256={:x}", digest.finalize());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(gpu) = gpu {
        gpu.finish()?;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let EvalGraph::Qsa(qsa) = graph {
        qsa.finish()?;
    }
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
