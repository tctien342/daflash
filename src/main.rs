use daflash::{assets, pack::QfnPack};
use sha2::{Digest, Sha256};
use std::{env, ffi::OsString, path::PathBuf, process::ExitCode};

mod eval;

const USAGE: &str = "Usage: daflash inspect <UD-IQ4_XS-directory> --weight-budget-gib <GiB>\n\
       daflash eval <directory> --weight-budget-gib <GiB> --tokens <id[,id...]> [--logits <final-row-file> | --all-logits <all-rows-file>] [--g1-prepared-head]\n\
       daflash serve <directory> --weight-budget-gib <GiB> --listen <loopback-IP:port> --context <1..4096> [--slots <1..4>] [--state-budget-mib <MiB>]\n\
The ceiling covers weight snapshots only; it is not a reservation of RAM.\n\
--g1-prepared-head is an experimental G1 correctness arm: eval defaults to the raw head and serve has no such option.";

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
            let options = EvalOptions::parse(args)?;
            eval::evaluate(
                &QfnPack::open(&dir, budget)?,
                &ids,
                options.rows,
                options.output.as_deref(),
                options.head,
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

/// Optional `eval` arguments. `--logits`/`--all-logits` and the experimental
/// `--g1-prepared-head` selector are each accepted at most once, in any order;
/// everything else is a usage error and the default head policy stays raw. Each
/// output selection takes one path operand, never another option token.
struct EvalOptions {
    rows: eval::Rows,
    output: Option<PathBuf>,
    head: eval::Head,
}

impl EvalOptions {
    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, String> {
        let (mut rows, mut output, mut head) = (None, None, None);
        while let Some(flag) = args.next() {
            match flag.to_str() {
                Some("--g1-prepared-head") if head.is_none() => head = Some(eval::Head::G1Prepared),
                Some(flag @ ("--logits" | "--all-logits")) if rows.is_none() => {
                    rows = Some(if flag == "--all-logits" {
                        eval::Rows::All
                    } else {
                        eval::Rows::Final
                    });
                    output = Some(output_path(flag, args.next().ok_or(USAGE)?)?);
                }
                _ => return Err(USAGE.into()),
            }
        }
        Ok(Self {
            rows: rows.unwrap_or(eval::Rows::Final),
            output,
            head: head.unwrap_or(eval::Head::Raw),
        })
    }
}

/// DEV-02: the `--logits`/`--all-logits` operand is a path, so a token that still
/// looks like an option is a missing operand. Rejecting the `--` prefix by byte
/// keeps `--all-logits --g1-prepared-head` from running the raw head under a file
/// named after the experimental selector, while a non-UTF-8 name or `./--name`
/// remains a path.
fn output_path(flag: &str, operand: OsString) -> Result<PathBuf, String> {
    if operand.as_encoded_bytes().starts_with(b"--") {
        return Err(format!(
            "{flag} needs an output path; option-like tokens are not paths"
        ));
    }
    Ok(PathBuf::from(operand))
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

    #[test]
    fn eval_takes_one_head_selector_and_one_output_selection() {
        let options = |flags: &[&str]| EvalOptions::parse(flags.iter().map(OsString::from));
        let default = options(&[]).unwrap();
        assert_eq!(default.rows, eval::Rows::Final);
        assert_eq!(default.output, None);
        assert_eq!(default.head, eval::Head::Raw);

        let rows = PathBuf::from("rows.f32le");
        let all = options(&["--all-logits", "rows.f32le", "--g1-prepared-head"]).unwrap();
        assert_eq!(all.rows, eval::Rows::All);
        assert_eq!(all.output, Some(rows));
        assert_eq!(all.head, eval::Head::G1Prepared);

        let final_row = options(&["--g1-prepared-head", "--logits", "final.f32le"]).unwrap();
        assert_eq!(final_row.rows, eval::Rows::Final);
        assert_eq!(final_row.output, Some(PathBuf::from("final.f32le")));
        assert_eq!(final_row.head, eval::Head::G1Prepared);

        for invalid in [
            &["--g1-prepared-head", "--g1-prepared-head"][..],
            &["--all-logits", "a", "--logits", "b"][..],
            &["--logits", "a", "--all-logits", "b"][..],
            &["--all-logits", "a", "--all-logits", "b"][..],
            &[
                "--g1-prepared-head",
                "--g1-prepared-head",
                "--all-logits",
                "a",
            ][..],
            &["--all-logits"][..],
            &["--all-logits", "--g1-prepared-head"][..],
            &["--logits", "--all-logits", "rows.f32le"][..],
            &["--logits", "--"][..],
            &["--g1_prepared_head"][..],
            &["--prepared-head"][..],
            &["rows.f32le"][..],
        ] {
            assert!(options(invalid).is_err(), "accepted {invalid:?}");
        }
    }

    #[test]
    fn eval_output_operand_is_a_path_only_when_it_does_not_start_with_two_dashes() {
        use std::os::unix::ffi::OsStringExt;

        let parse = |flags: Vec<OsString>| EvalOptions::parse(flags.into_iter());
        // A following option is a missing operand in either selection position.
        assert!(parse(vec!["--all-logits".into(), "--g1-prepared-head".into()]).is_err());
        assert!(
            parse(vec![
                "--g1-prepared-head".into(),
                "--logits".into(),
                "--all-logits".into(),
            ])
            .is_err()
        );

        // The rule is the leading bytes, not the whole token: a named file that
        // merely contains dashes stays a path and keeps the raw default.
        let dashed = parse(vec!["--logits".into(), "./--final.f32le".into()]).unwrap();
        assert_eq!(dashed.rows, eval::Rows::Final);
        assert_eq!(dashed.output, Some(PathBuf::from("./--final.f32le")));
        assert_eq!(dashed.head, eval::Head::Raw);

        // Non-UTF-8 operands are paths, so the check works on bytes.
        let raw = OsString::from_vec(b"rows\xff.f32le".to_vec());
        let non_utf8 = parse(vec!["--all-logits".into(), raw.clone()]).unwrap();
        assert_eq!(non_utf8.rows, eval::Rows::All);
        assert_eq!(non_utf8.output, Some(PathBuf::from(raw)));
        assert!(
            parse(vec![
                "--logits".into(),
                OsString::from_vec(b"--\xff".to_vec())
            ])
            .is_err()
        );
    }
}
