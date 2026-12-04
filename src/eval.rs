//! Explicit-token, target-only numerical qualification entry point (no renderer or sampler).
use daflash::{
    cpu::{QfnCpu, greedy, numa::CpuExecution, slices::Capture},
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
    writer: &mut (impl Write + ?Sized),
) -> std::io::Result<()> {
    if rows == Rows::All || is_last {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: f32 has no padding; its native bytes are the required
            // little-endian representation. The view borrows this row only.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    values.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(values),
                )
            };
            writer.write_all(bytes)?;
            digest.update(bytes);
        }
        #[cfg(target_endian = "big")]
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
        None,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        None,
    )
}

pub fn evaluate_with_gpu_experts(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
    execution: Option<Arc<CpuExecution>>,
) -> Result<(), String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let cubin = daflash::gpu_experts::HybridOptions::required_expert_image()?;
        evaluate_inner(pack, ids, rows, output, execution, None, Some(cubin))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (pack, ids, rows, output, execution);
        Err("--gpu-experts is available only on Linux x86-64".into())
    }
}

pub fn evaluate_capture(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
    execution: Option<Arc<CpuExecution>>,
    capture: Capture,
) -> Result<(), String> {
    evaluate_inner(
        pack,
        ids,
        rows,
        output,
        execution,
        Some(capture),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        None,
    )
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn head_option(
    value: Option<std::ffi::OsString>,
    capture: bool,
) -> Result<Option<std::path::PathBuf>, String> {
    let Some(path) = value else { return Ok(None) };
    if capture {
        return Err("slice capture requires CPU-only eval".into());
    }
    if path.is_empty() {
        return Err("DAFLASH_HEAD_CUBIN must name a cubin".into());
    }
    Ok(Some(path.into()))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn router_option(
    value: Option<std::ffi::OsString>,
    head_enabled: bool,
) -> Result<Option<std::path::PathBuf>, String> {
    let Some(path) = value else { return Ok(None) };
    if path.is_empty() {
        return Err("DAFLASH_ROUTER_CUBIN must name a cubin".into());
    }
    if !head_enabled {
        return Err(
            "DAFLASH_ROUTER_CUBIN requires the composed eval with DAFLASH_HEAD_CUBIN".into(),
        );
    }
    Ok(Some(path.into()))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn hybrid_prefill_width(value: Option<std::ffi::OsString>) -> Result<Option<usize>, String> {
    let Some(value) = value else { return Ok(None) };
    value
        .to_str()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|width| (2..=daflash::cpu::GpuMixerEval::PREFILL_MAX_CHUNK).contains(width))
        .map(Some)
        .ok_or_else(|| "DAFLASH_HYBRID_PREFILL must be a chunk width from 2 to 512".into())
}

fn emit_row(
    rows: Rows,
    is_last: bool,
    token: u32,
    position: u64,
    logits: &[f32],
    digest: &mut Sha256,
    writer: &mut dyn Write,
) -> Result<(), String> {
    let next = greedy(logits).ok_or("step returned no finite decision")?;
    record_row(rows, is_last, logits, digest, writer).map_err(|e| e.to_string())?;
    println!(
        "position={position} consumed={token} logits={} greedy={next}",
        logits.len()
    );
    Ok(())
}

enum EvalGraph<'a> {
    Cpu(QfnCpu<'a>),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Mixers(Box<daflash::cpu::GpuMixerEval<'a>>),
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn reject_unsupported_mixers(capture: bool) -> Result<(), String> {
    if std::env::var_os("DAFLASH_HYBRID_PREFILL").is_some()
        || std::env::var_os("DAFLASH_DENSE_PREFILL").is_some()
        || std::env::var_os("DAFLASH_LAYER_PREFILL").is_some()
    {
        return Err("hybrid prompt prefill is available only on Linux x86-64".into());
    }
    let qsa_image = std::env::var_os("DAFLASH_QSA_CUBIN");
    match std::env::var_os("DAFLASH_QSA_MODE").as_deref() {
        None => {}
        Some(mode) if mode == "selected" => {}
        Some(mode) if mode == "full" && qsa_image.is_some() => {}
        Some(_) => {
            return Err(
                "DAFLASH_QSA_MODE must be selected or full (full requires DAFLASH_QSA_CUBIN)"
                    .into(),
            );
        }
    };

    if std::env::var_os("DAFLASH_ROUTER_CUBIN").is_some() {
        return Err("CUDA router eval is available only on Linux x86-64".into());
    }
    if std::env::var_os("DAFLASH_HEAD_CUBIN").is_some() {
        return Err("CUDA head eval is available only on Linux x86-64".into());
    }
    let gdn_image = std::env::var_os("DAFLASH_GDN_CUBIN");
    let hc_image = std::env::var_os("DAFLASH_HC_CUBIN");
    if capture && (qsa_image.is_some() || gdn_image.is_some() || hc_image.is_some()) {
        return Err("slice capture requires CPU-only eval".into());
    }
    if hc_image.is_some() && qsa_image.is_none() && gdn_image.is_none() {
        return Err("DAFLASH_HC_CUBIN requires a QSA or GDN mixer eval".into());
    }
    if qsa_image.is_some() || gdn_image.is_some() {
        return Err("GPU mixer eval is available only on Linux x86-64".into());
    }
    Ok(())
}

fn evaluate_inner(
    pack: &QfnPack,
    ids: &[u32],
    rows: Rows,
    output: Option<&Path>,
    execution: Option<Arc<CpuExecution>>,
    mut capture: Option<Capture>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))] experts: Option<std::path::PathBuf>,
) -> Result<(), String> {
    // Refuse to truncate an existing receipt. A short/incomplete dump is never
    // accepted: consumers check the exit code, expected row count and digest.
    let mut writer: Box<dyn Write> = match output {
        Some(path) => Box::new(BufWriter::new(
            File::create_new(path).map_err(|e| e.to_string())?,
        )),
        None => Box::new(std::io::sink()),
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    reject_unsupported_mixers(capture.is_some())?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let options = daflash::gpu_experts::HybridOptions::for_eval(experts, capture.is_some())?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let chunk = hybrid_prefill_width(std::env::var_os("DAFLASH_HYBRID_PREFILL"))?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let dense_width = dense_prefill_width(std::env::var_os("DAFLASH_DENSE_PREFILL"), chunk)?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let layer_major = layer_prefill_option(
        std::env::var_os("DAFLASH_LAYER_PREFILL"),
        dense_width,
        ids.len(),
        rows,
    )?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if chunk.is_some() && (capture.is_some() || (rows == Rows::Final && dense_width.is_none())) {
        return Err(
            "hybrid prompt prefill requires no slice capture and --all-logits or dense mode".into(),
        );
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let mut gpu = None;
    let cpu = |execution: &Option<Arc<CpuExecution>>| {
        match execution {
            Some(execution) => QfnCpu::with_execution(pack, Arc::clone(execution)),
            None => QfnCpu::new(pack),
        }
        .map_err(|e| e.to_string())
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let mut graph = EvalGraph::Cpu(cpu(&execution)?);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let head = head_option(std::env::var_os("DAFLASH_HEAD_CUBIN"), capture.is_some())?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let router = router_option(std::env::var_os("DAFLASH_ROUTER_CUBIN"), head.is_some())?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if dense_width.is_some() && head.is_none() {
        return Err("DAFLASH_DENSE_PREFILL requires DAFLASH_HEAD_CUBIN".into());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let mut graph = if let Some(head) = head {
        use daflash::cpu::GpuMixerEval;
        let owner = if layer_major {
            let router_prefill =
                std::env::var_os("DAFLASH_ROUTER_PREFILL_CUBIN").map(std::path::PathBuf::from);
            GpuMixerEval::open_layer_prompt_eval(
                pack,
                ids.len(),
                &options,
                &head,
                router.as_deref(),
                router_prefill.as_deref(),
                dense_width.ok_or("layer-major eval requires dense admission")?,
                execution,
            )?
        } else {
            GpuMixerEval::open_prompt_eval(
                pack,
                ids.len(),
                &options,
                &head,
                router.as_deref(),
                dense_width,
                execution,
            )?
        };
        EvalGraph::Mixers(Box::new(owner))
    } else if options.has_mixers() {
        EvalGraph::Mixers(Box::new(daflash::cpu::GpuMixerEval::open_hybrid(
            pack,
            ids.len(),
            options.qsa(),
            options.gdn(),
            options.hc(),
            options.experts(),
            execution,
        )?))
    } else {
        if let Some(path) = options.experts() {
            gpu = Some(daflash::gpu_experts::GpuExperts::open(pack, path)?);
        }
        EvalGraph::Cpu(cpu(&execution)?)
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let profile = std::env::var_os("DAFLASH_HYBRID_PROFILE").is_some();
    let mut digest = Sha256::new();
    let start = std::time::Instant::now();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(chunk) = chunk {
        let EvalGraph::Mixers(mixers) = graph else {
            return Err("DAFLASH_HYBRID_PREFILL requires a composed GPU eval".into());
        };
        if profile {
            mixers.profile_residual_cpu();
        }
        let all = rows == Rows::All;
        let (outputs, ready_ns) = match (layer_major, all) {
            (true, _) => {
                let (settled, outputs) = mixers.prefill_layer_major(ids, all)?;
                let ready_ns = (!all).then(|| start.elapsed().as_nanos());
                settled.finish()?;
                (outputs, ready_ns)
            }
            (false, false) => {
                let (settled, logits) = mixers.prefill_for_decode(ids, chunk)?;
                let ready_ns = start.elapsed().as_nanos();
                settled.finish()?;
                (vec![logits], Some(ready_ns))
            }
            (false, true) => (mixers.prefill(ids, chunk)?, None),
        };
        let n = if all { ids.len() } else { 1 };
        if outputs.len() != n || n > ids.len() {
            return Err("incomplete GPU prompt result".into());
        }
        let first = ids.len() - n;
        for (i, (&id, row)) in ids[first..].iter().zip(outputs).enumerate() {
            emit_row(
                rows,
                i + 1 == n,
                id,
                (first + i + 1) as u64,
                &row,
                &mut digest,
                &mut *writer,
            )?;
        }
        let scope = if all { "all" } else { "final" };
        writer.flush().map_err(|e| e.to_string())?;
        println!("{scope}_logits_f32le_sha256={:x}", digest.finalize());
        if let Some(ns) = ready_ns {
            println!(
                "eval_prompt_ready chunk={chunk} tokens={} wall_ns={ns}",
                ids.len()
            );
        }
        let mode = if layer_major {
            "layer_prefill"
        } else {
            "hybrid_prefill"
        };
        println!(
            "eval_pass mode={mode} chunk={chunk} tokens={} wall_ns={}",
            ids.len(),
            start.elapsed().as_nanos()
        );
        return Ok(());
    }
    for (i, &id) in ids.iter().enumerate() {
        let (position, logits) = match &mut graph {
            EvalGraph::Cpu(cpu) => {
                let logits = if let Some(capture) = capture.as_mut() {
                    capture.step(cpu, id)
                } else {
                    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                    if let Some(gpu) = gpu.as_mut() {
                        cpu.step_with_gpu_experts(id, gpu)
                    } else {
                        cpu.step(id)
                    }
                    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                    cpu.step(id)
                };
                (cpu.position(), logits)
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            EvalGraph::Mixers(mixers) => {
                if profile && i == 1 {
                    mixers.profile_residual_cpu();
                }
                let logits = mixers.step(id);
                (mixers.position(), logits)
            }
        };
        let logits = logits.map_err(|e| e.to_string())?;
        emit_row(
            rows,
            i + 1 == ids.len(),
            id,
            position,
            &logits,
            &mut digest,
            &mut *writer,
        )?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    if let Some(capture) = capture {
        capture.finish()?;
    }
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
    println!(
        "eval_pass mode=token_by_token chunk=1 tokens={} wall_ns={}",
        ids.len(),
        start.elapsed().as_nanos()
    );
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn dense_prefill_width(
    opt_in: Option<std::ffi::OsString>,
    chunk: Option<usize>,
) -> Result<Option<usize>, String> {
    match opt_in.as_deref() {
        None => Ok(None),
        Some(value) if value == "1" => chunk
            .map(Some)
            .ok_or_else(|| "DAFLASH_DENSE_PREFILL requires DAFLASH_HYBRID_PREFILL".into()),
        Some(_) => Err("DAFLASH_DENSE_PREFILL accepts only 1 or unset".into()),
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn layer_prefill_option(
    value: Option<std::ffi::OsString>,
    dense_width: Option<usize>,
    tokens: usize,
    output: Rows,
) -> Result<bool, String> {
    match value.as_deref() {
        None => Ok(false),
        Some(value) if value == "1" => {
            if dense_width.is_none() {
                return Err("DAFLASH_LAYER_PREFILL requires dense prompt eval".into());
            }
            if !(1..=daflash::cpu::GpuMixerEval::LAYER_PROMPT_MAX).contains(&tokens) {
                return Err("layer-major eval requires 1–4096 tokens".into());
            }
            if output == Rows::All && tokens > daflash::cpu::GpuMixerEval::PREFILL_MAX_PROMPT {
                return Err("layer-major eval above 2048 tokens requires --logits".into());
            }
            Ok(true)
        }
        Some(_) => Err("DAFLASH_LAYER_PREFILL accepts only 1 or unset".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn layer_prefill_is_opt_in_and_bounded() {
        assert!(!layer_prefill_option(None, Some(512), 4096, Rows::Final).unwrap());
        assert!(layer_prefill_option(Some("1".into()), Some(512), 4096, Rows::Final).unwrap());
        assert!(layer_prefill_option(Some("1".into()), Some(512), 4097, Rows::Final).is_err());
        assert!(layer_prefill_option(Some("1".into()), Some(512), 2048, Rows::All).unwrap());
        assert!(layer_prefill_option(Some("1".into()), Some(512), 2049, Rows::All).is_err());
        assert!(layer_prefill_option(Some("1".into()), None, 128, Rows::All).is_err());
        assert!(layer_prefill_option(Some("0".into()), Some(512), 128, Rows::All).is_err());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn dense_prefill_requires_explicit_chunk_mode() {
        assert_eq!(dense_prefill_width(None, Some(32)).unwrap(), None);
        assert_eq!(
            dense_prefill_width(Some("1".into()), Some(512)).unwrap(),
            Some(512)
        );
        assert!(dense_prefill_width(Some("1".into()), None).is_err());
        assert!(dense_prefill_width(Some("0".into()), Some(32)).is_err());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn head_option_is_explicit_and_incompatible_with_capture() {
        assert_eq!(head_option(None, true).unwrap(), None);
        assert!(head_option(Some("head.cubin".into()), true).is_err());
        assert!(head_option(Some("".into()), false).is_err());
        assert_eq!(
            head_option(Some("head.cubin".into()), false)
                .unwrap()
                .as_deref(),
            Some(Path::new("head.cubin"))
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn router_option_is_explicit_and_requires_composed_eval() {
        assert_eq!(router_option(None, false).unwrap(), None);
        assert!(router_option(Some("router.cubin".into()), false).is_err());
        assert!(router_option(Some("".into()), true).is_err());
        assert_eq!(
            router_option(Some("router.cubin".into()), true)
                .unwrap()
                .as_deref(),
            Some(Path::new("router.cubin"))
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn prefill_opt_in_is_bounded() {
        assert_eq!(hybrid_prefill_width(None).unwrap(), None);
        assert_eq!(hybrid_prefill_width(Some("16".into())).unwrap(), Some(16));
        assert_eq!(hybrid_prefill_width(Some("32".into())).unwrap(), Some(32));
        assert_eq!(hybrid_prefill_width(Some("512".into())).unwrap(), Some(512));
        for invalid in ["", "0", "1", "513", "x", "-2"] {
            assert!(hybrid_prefill_width(Some(invalid.into())).is_err());
        }
    }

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
