use daflash::{assets, pack::QfnPack};
use sha2::{Digest, Sha256};
use std::{env, ffi::OsString, path::PathBuf, process::ExitCode};

mod eval;

const USAGE: &str = "Usage: daflash inspect <UD-IQ4_XS-directory> --weight-budget-gib <GiB>\n\
       daflash eval <directory> --weight-budget-gib <GiB> --tokens <id[,id...]> [--logits <final-row-file> | --all-logits <all-rows-file>]\n\
       daflash serve <directory> --weight-budget-gib <GiB> --listen <loopback-IP:port> --context <1..4096> [--slots <1..4>] [--state-budget-mib <MiB>]\n\
The ceiling covers weight snapshots only; it is not a reservation of RAM.";

fn run(mut args: impl Iterator<Item = OsString>) -> Result<(), String> {
    let cmd = args
        .next()
        .and_then(|s| s.into_string().ok())
        .ok_or(USAGE)?;
    if cmd == "--help" || cmd == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    if !matches!(cmd.as_str(), "inspect" | "eval" | "serve") {
        return Err(USAGE.into());
    }
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    if args.next().as_deref() != Some("--weight-budget-gib".as_ref()) {
        return Err(USAGE.into());
    }
    let budget = args
        .next()
        .and_then(|v| v.into_string().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .and_then(|v| v.checked_mul(1 << 30))
        .ok_or("invalid --weight-budget-gib")?;
    match cmd.as_str() {
        "inspect" => {
            if args.next().is_some() {
                return Err(USAGE.into());
            }
            inspect(&QfnPack::open(&dir, budget)?)
        }
        "eval" => {
            if args.next().as_deref() != Some("--tokens".as_ref()) {
                return Err(USAGE.into());
            }
            let ids = args
                .next()
                .and_then(|s| s.into_string().ok())
                .ok_or(USAGE)?;
            let ids = ids
                .split(',')
                .map(|s| s.parse::<u32>().map_err(|_| "invalid --tokens list"))
                .collect::<Result<Vec<_>, _>>()?;
            let (selection, out) = match args.next() {
                None => (eval::Rows::Final, None),
                Some(s) if s == "--logits" || s == "--all-logits" => {
                    let rows = if s == "--all-logits" {
                        eval::Rows::All
                    } else {
                        eval::Rows::Final
                    };
                    (rows, Some(PathBuf::from(args.next().ok_or(USAGE)?)))
                }
                Some(_) => return Err(USAGE.into()),
            };
            if args.next().is_some() {
                return Err(USAGE.into());
            }
            eval::evaluate(
                &QfnPack::open(&dir, budget)?,
                &ids,
                selection,
                out.as_deref(),
            )
        }
        "serve" => {
            let ServeOptions {
                addr,
                slots,
                context,
                state_budget_bytes,
            } = ServeOptions::parse(args)?;
            let engine = daflash::serving::CpuChat::prepare_with_state_budget(
                QfnPack::open(&dir, budget)?,
                slots,
                context,
                state_budget_bytes,
            )?;
            let server = daflash::wire::Server::bind(addr, std::sync::Arc::new(engine))
                .map_err(|e| e.to_string())?;
            eprintln!(
                "listening={} backend=cpu mode=greedy model={}",
                server.local_addr().map_err(|e| e.to_string())?,
                daflash::serving::MODEL
            );
            server
                .serve(&std::sync::atomic::AtomicBool::new(false))
                .map_err(|e| e.to_string())
        }
        _ => unreachable!(),
    }
}

struct ServeOptions {
    addr: std::net::SocketAddr,
    slots: usize,
    context: usize,
    state_budget_bytes: usize,
}

impl ServeOptions {
    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, String> {
        let (mut addr, mut slots, mut context, mut state_budget_mib) = (None, None, None, None);
        while let Some(flag) = args.next() {
            let v = args
                .next()
                .and_then(|s| s.into_string().ok())
                .ok_or(USAGE)?;
            match flag.to_str() {
                Some("--listen") if addr.is_none() => {
                    addr = Some(
                        v.parse::<std::net::SocketAddr>()
                            .map_err(|_| "invalid listen address")?,
                    )
                }
                Some("--state-budget-mib") if state_budget_mib.is_none() => {
                    state_budget_mib =
                        Some(v.parse::<usize>().map_err(|_| "invalid CPU state budget")?);
                }
                Some("--slots") if slots.is_none() => {
                    slots = Some(v.parse::<usize>().map_err(|_| "invalid slot cap")?)
                }
                Some("--context") if context.is_none() => {
                    context = Some(v.parse::<usize>().map_err(|_| "invalid context limit")?)
                }
                _ => return Err(USAGE.into()),
            }
        }
        let addr = addr.ok_or("missing --listen")?;
        let context = context.ok_or("missing --context")?;
        let slots = slots.unwrap_or(daflash::slots::DEFAULT_SLOT_CAP);
        if !addr.ip().is_loopback() || !(1..=4).contains(&slots) || !(1..=4096).contains(&context) {
            return Err(USAGE.into());
        }
        let state_budget_bytes = state_budget_mib
            .unwrap_or(daflash::serving::DEFAULT_STATE_BUDGET_MIB)
            .checked_mul(1 << 20)
            .filter(|&n| n != 0)
            .ok_or("invalid CPU state budget")?;
        Ok(Self {
            addr,
            slots,
            context,
            state_budget_bytes,
        })
    }
}

fn inspect(pack: &QfnPack) -> Result<(), String> {
    let values = pack.inspect_ple_row(0)?;
    if values.iter().any(|x| !x.is_finite()) {
        return Err("non-finite first PLE row".into());
    }
    let mut sha = Sha256::new();
    for x in &values {
        sha.update(x.to_le_bytes());
    }
    println!(
        "revision={} shards={} verified_weight_bytes={} tensors={}",
        assets::REVISION,
        assets::SHARDS.len(),
        assets::weight_bytes(),
        pack.tensor_count()
    );
    println!(
        "native_ple={} ggml_type={} shape={:?} physical_row=0 values={} f32le_sha256={:x}",
        pack.schema().native_ple.name,
        pack.schema().native_ple.dtype.ggml(),
        pack.schema().native_ple.shape,
        values.len(),
        sha.finalize()
    );
    println!("pack_verified=true text_ready=false");
    Ok(())
}

fn main() -> ExitCode {
    match run(env::args_os().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("daflash: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_pool_defaults_to_four_and_accepts_an_explicit_lower_cap() {
        let options = |flags: &[&str]| ServeOptions::parse(flags.iter().map(OsString::from));
        let base = ["--context", "1024", "--listen", "127.0.0.1:0"];
        let defaults = options(&base).unwrap();
        assert_eq!(defaults.slots, 4);
        assert_eq!(
            defaults.state_budget_bytes,
            daflash::serving::DEFAULT_STATE_BUDGET_MIB << 20
        );
        for invalid in ["0", "18446744073709551615", "-1"] {
            let mut args = base.to_vec();
            args.extend(["--state-budget-mib", invalid]);
            assert!(options(&args).is_err());
        }
        let mut explicit = base.to_vec();
        explicit.extend(["--slots", "1"]);
        assert_eq!(options(&explicit).unwrap().slots, 1);
        explicit.extend(["--slots", "2"]);
        assert!(options(&explicit).is_err());
    }
}
