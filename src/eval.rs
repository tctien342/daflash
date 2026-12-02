//! Explicit-token, target-only numerical qualification entry point (no renderer or sampler).
use daflash::{
    cpu::{QfnCpu, greedy, numa::CpuExecution},
    pack::QfnPack,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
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
        None,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        None,
    )
}

/// The same dump over one shared CPU pool set. The caller builds the pools once
/// for the whole run; every step of this evaluation reuses that executor.
pub fn evaluate_with_execution(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
    execution: Arc<CpuExecution>,
) -> Result<(), String> {
    evaluate_inner(
        pack,
        ids,
        rows,
        output,
        Some(execution),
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
        evaluate_inner(pack, ids, rows, output, None, Some(Path::new(&cubin)))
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
    Mixers(Box<daflash::cpu::GpuMixerEval<'a>>),
}

fn evaluate_inner(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
    execution: Option<Arc<CpuExecution>>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))] experts: Option<&Path>,
) -> Result<(), String> {
    // Refuse to truncate an existing receipt. A short/incomplete dump is never
    // accepted: consumers check the exit code, expected row count and digest.
    let mut writer: Box<dyn Write> = match output {
        Some(path) => Box::new(BufWriter::new(
            File::create_new(path).map_err(|e| e.to_string())?,
        )),
        None => Box::new(std::io::sink()),
    };
    // Temporary eval-only development seam. Before serving uses CUDA mixers,
    // Runtime must replace these opt-ins with explicit configuration.
    let qsa_image = std::env::var_os("DAFLASH_QSA_CUBIN");
    let gdn_image = std::env::var_os("DAFLASH_GDN_CUBIN");
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    if qsa_image.is_some() || gdn_image.is_some() {
        return Err("GPU mixer eval is available only on Linux x86-64".into());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let mut gpu = None;
    let mut graph = match (qsa_image.as_deref(), gdn_image.as_deref()) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        (qsa, gdn) if qsa.is_some() || gdn.is_some() => {
            if execution.is_some() {
                return Err("CPU execution pools and CUDA mixer eval are separate fixtures".into());
            }
            let preset = std::env::var_os("DAFLASH_QSA_KERNEL");
            let preset = match preset.as_deref() {
                None => "ordinary",
                Some(name) => name
                    .to_str()
                    .ok_or("DAFLASH_QSA_KERNEL must be ordinary or online")?,
            };
            let gdn_layers = std::env::var_os("DAFLASH_GDN_LAYERS");
            let gdn = gdn
                .map(|path| -> Result<_, String> {
                    let all = match gdn_layers.as_deref().and_then(std::ffi::OsStr::to_str) {
                        Some("all") => true,
                        Some("layer0") => false,
                        None if gdn_layers.is_none() => false,
                        _ => return Err("DAFLASH_GDN_LAYERS must be layer0 or all".into()),
                    };
                    Ok((Path::new(path), all))
                })
                .transpose()?;
            let qsa_layers = std::env::var_os("DAFLASH_QSA_LAYERS");
            let qsa = qsa
                .map(|path| -> Result<_, String> {
                    let all = match qsa_layers.as_deref().and_then(std::ffi::OsStr::to_str) {
                        Some("all") => true,
                        Some("layer3") => false,
                        None if qsa_layers.is_none() => false,
                        _ => return Err("DAFLASH_QSA_LAYERS must be layer3 or all".into()),
                    };
                    Ok((Path::new(path), preset, all))
                })
                .transpose()?;
            EvalGraph::Mixers(Box::new(daflash::cpu::GpuMixerEval::open_hybrid(
                pack,
                ids.len(),
                qsa,
                gdn,
                experts,
            )?))
        }
        _ => {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if let Some(path) = experts {
                gpu = Some(daflash::gpu_experts::GpuExperts::open(pack, path)?);
            }
            EvalGraph::Cpu(
                match &execution {
                    Some(execution) => QfnCpu::with_execution(pack, Arc::clone(execution)),
                    None => QfnCpu::new(pack),
                }
                .map_err(|e| e.to_string())?,
            )
        }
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
            EvalGraph::Mixers(mixers) => {
                let logits = mixers.step(id);
                (mixers.position(), logits)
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
    if let EvalGraph::Mixers(mixers) = graph {
        mixers.finish()?;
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
