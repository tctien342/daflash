use daflash::{
    assets,
    config::StartupOptions,
    pack::QfnPack,
    serving::{CpuPoolConfig, NumaPolicy, cpu_pools::CpuSelection, startup::VisionConfig},
};
use sha2::{Digest, Sha256};
use std::{env, ffi::OsString, path::Path, path::PathBuf, process::ExitCode};

mod eval;
mod slice_cli;

const USAGE: &str = "Usage: daflash inspect <UD-IQ4_XS-directory> --weight-budget-gib <GiB>\n\
       daflash eval <directory> --weight-budget-gib <GiB> [--mmap-weights [--trust-weights] | --snapshot-weights] [--gpu-experts] [--cpu-threads <1..1024> [--numa-policy local|spread]] --tokens <id[,id...]> [--logits <final-row-file> | --all-logits <all-rows-file>] [--capture-slices <new-dir>]\n\
       daflash slice <dir> --layers <ids|gdn|qsa|moe|head> [--positions <a..b>] [--repeat N] [--cpu-threads N] [--trust-weights]\n\
       daflash serve <directory> --weight-budget-gib <GiB> [--mmap-weights [--trust-weights] | --snapshot-weights] --listen <loopback-IP:port> [--context <1..4096>] [--slots <1..4>] [--state-budget-mib <MiB>] [--startup-admission-seconds <1..600>] [--gpu-experts (single slot)] [--cpu-threads <1..1024> [--numa-policy local|spread]] [--config <path> [--panel-listen <loopback-IP:port>]] [--vision-projector <path> --vision-cores <id[,id...]>]\n\
The ceiling caps logical weight bytes in both modes; it is not a reservation of RAM.\n\
serve reads a context limit from --context or profiles.context_limit in --config; one is\n\
required. A CLI number wins over the same setting in --config. --panel-listen starts the\n\
operator Panel on its own loopback socket, requires --config, and resolves\n\
panel.operator_token_ref (env:NAME) to a 64-character lowercase hex bearer token.\n\
serve binds its listeners first and then builds the route on one worker: GET /healthz\n\
answers the readiness phases meanwhile, and a generation request waits at most\n\
--startup-admission-seconds (default 120) for the canary before it is refused.\n\
--snapshot-weights copies and verifies every shard in private anonymous memory, and the\n\
source may change afterwards. --mmap-weights authenticates every shard by hashing the opened\n\
descriptor with 1 MiB buffered reads, then serves tensors from a read-only MAP_SHARED view of\n\
that same file instead of an imported copy. The hash itself prefaults no weight page. It\n\
requires the operator to keep those shard files unmodified and untruncated until the process\n\
ends: a timestamp and identity check runs before the mapping and again before the pack is used,\n\
but it cannot stop a write that arrives later. --trust-weights may follow --mmap-weights to\n\
skip only that payload hash, which keeps the manifest length, regular-file, header, identity\n\
and schema checks plus the same immutability promise, and prints for every shard the digest it\n\
did not check and the inode identity it recorded. Without a weight-mode flag, eval and serve\n\
map every shard only when the kernel reports an fs-verity seal on each opened descriptor, and\n\
otherwise copy the whole pack. inspect always copies.\n\
--gpu-experts uses the SM120 cubin at DAFLASH_EXPERT_CUBIN for resident experts.\n\
serve also accepts the gpu.hybrid.cubin_dir startup preset, with explicit DAFLASH_* overrides.\n\
--cpu-threads N runs the CPU graph over N affinity-pinned pool threads, chosen once\n\
from this process's allowed CPUs: --numa-policy local (the default) keeps every\n\
thread on the lowest node that can hold them, and spread deals them round robin over\n\
the allowed nodes. Without --cpu-threads the CPU route takes every CPU this process\n\
may run on, from the affinity-intersected topology, local for one executable NUMA\n\
node and spread otherwise; a host with one runnable CPU, or a platform with no\n\
topology to read, stays serial. --cpu-threads 1 is the serial route itself, reads no\n\
topology, and leaves a policy beside it inert. The flags are one choice: a policy\n\
without a thread count, a repeated flag, a count the allowed mask cannot cover and an\n\
explicit GPU/CPU mix are refused, never quietly replaced by another node or by the\n\
serial route. A GPU eval selects no implicit pool. serve publishes the pools it\n\
actually pinned under devices.cpu.execution of /v1/engine/stats, and an automatic\n\
selection this host cannot pin fails startup instead of serving serial.";

/// The bounded startup wait one generation request may spend before `serve`
/// answers overload, so a client is never held for a load with no ceiling.
const DEFAULT_STARTUP_ADMISSION_SECONDS: u64 = 120;
const MAX_STARTUP_ADMISSION_SECONDS: u64 = 600;

/// How `eval` and `serve` hold shard bytes; the omitted flag means `Auto`. A
/// weight-mode flag may later join this one enum (for example native experts off
/// the device), so every caller keeps one `open` seam and one CLI position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightMode {
    Auto,
    Mmap,
    /// `--mmap-weights --trust-weights`: map the pack and skip the payload hash.
    TrustedMmap,
    Snapshot,
}

impl WeightMode {
    fn of(flag: &OsString) -> Option<Self> {
        match flag.to_str()? {
            "--mmap-weights" => Some(Self::Mmap),
            "--snapshot-weights" => Some(Self::Snapshot),
            _ => None,
        }
    }

    /// Open the pack this way. Only the mapped modes assert the operator's
    /// immutability promise; `Auto` maps a shard only when the kernel sealed it, and
    /// `Snapshot` maps nothing. `TrustedMmap` skips just the payload digest, which
    /// the loader prints for every shard.
    fn open(self, dir: &Path, budget: u64) -> Result<QfnPack, String> {
        match self {
            Self::Auto => QfnPack::open_auto(dir, budget),
            // SAFETY: `--mmap-weights` is an operator statement that the shard
            // files named by this directory stay unmodified and untruncated for
            // the whole run; the pack then serves tensor bytes straight from those
            // inodes. The per-shard digest, descriptor and path identity checks run
            // before the mapping and again before the pack is used, but a write that
            // arrives after the last check is neither prevented nor observed.
            // `--trust-weights` keeps that promise and drops only the digest check,
            // on the operator's statement that these are the pinned bytes.
            Self::Mmap => unsafe { QfnPack::open_file_backed(dir, budget) },
            Self::TrustedMmap => unsafe { QfnPack::open_trusted_file_backed(dir, budget) },
            Self::Snapshot => QfnPack::open(dir, budget),
        }
    }
}

/// Read the optional weight-mode flag, accepted only directly after the
/// `--weight-budget-gib` value. Returns the mode and the first argument the caller
/// still has to read. The explicit modes are mutually exclusive, so a second flag
/// in that position is an error rather than an override. `--trust-weights` is a
/// modifier of `--mmap-weights` alone and must follow it directly; anywhere else it
/// is an unknown flag the caller rejects.
fn weight_mode(
    args: &mut impl Iterator<Item = OsString>,
) -> Result<(WeightMode, Option<OsString>), String> {
    let Some(first) = args.next() else {
        return Ok((WeightMode::Auto, None));
    };
    let Some(mut mode) = WeightMode::of(&first) else {
        return Ok((WeightMode::Auto, Some(first)));
    };
    let mut next = args.next();
    if mode == WeightMode::Mmap && next.as_deref() == Some("--trust-weights".as_ref()) {
        mode = WeightMode::TrustedMmap;
        next = args.next();
    }
    if next.as_ref().and_then(WeightMode::of).is_some() {
        return Err(USAGE.into());
    }
    Ok((mode, next))
}

/// Read the weight mode and the flags that follow it for `serve`.
fn serve_options(
    args: &mut impl Iterator<Item = OsString>,
) -> Result<(WeightMode, ServeOptions), String> {
    let (mode, next) = weight_mode(args)?;
    Ok((mode, ServeOptions::parse(next.into_iter().chain(args))?))
}

fn cpu_threads(value: Option<String>) -> Result<usize, String> {
    value
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or_else(|| "invalid --cpu-threads".into())
}

fn numa_policy(value: Option<String>) -> Result<NumaPolicy, String> {
    match value.as_deref() {
        Some("local") => Ok(NumaPolicy::Local),
        Some("spread") => Ok(NumaPolicy::Spread),
        _ => Err("invalid --numa-policy".into()),
    }
}

/// The next argument as text, for the values this parser reads as strings.
fn next_text(args: &mut impl Iterator<Item = OsString>) -> Option<String> {
    args.next().and_then(|value| value.into_string().ok())
}

/// The CPU pool choice, or the serial route. A policy without a thread count
/// describes no pool, so it is refused instead of being ignored.
fn cpu_selection(
    threads: Option<usize>,
    policy: Option<NumaPolicy>,
) -> Result<CpuSelection, String> {
    match (threads, policy) {
        // Nothing named: the CPU route takes every runnable CPU. The choice is
        // resolved once, at build, because it needs the live topology.
        (None, None) => Ok(CpuSelection::Auto),
        // One thread is the serial route exactly: no topology is read, and a
        // well-formed policy beside it describes a pool that does not exist.
        (Some(1), _) => Ok(CpuSelection::Serial),
        (Some(threads), policy) => CpuPoolConfig::new(threads, policy.unwrap_or(NumaPolicy::Local))
            .map(CpuSelection::Fixed),
        (None, Some(_)) => Err(USAGE.into()),
    }
}

fn run(mut args: impl Iterator<Item = OsString>) -> Result<(), String> {
    let cmd = args
        .next()
        .and_then(|s| s.into_string().ok())
        .ok_or(USAGE)?;
    if cmd == "--help" || cmd == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    if cmd == "slice" {
        return slice_cli::run(args);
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
    // The weight mode is shared by eval and serve and fixed to this position;
    // inspect takes no mode flag and keeps copying.
    match cmd.as_str() {
        "inspect" => {
            if args.next().is_some() {
                return Err(USAGE.into());
            }
            inspect(&QfnPack::open(&dir, budget)?)
        }
        "eval" => {
            let (mode, next) = weight_mode(&mut args)?;
            let gpu_experts = next.as_deref() == Some("--gpu-experts".as_ref());
            let mut next = if gpu_experts { args.next() } else { next };
            // An explicit pool also supplies the host graph in GPU eval.
            let (mut threads, mut policy) = (None, None);
            if next.as_deref() == Some("--cpu-threads".as_ref()) {
                threads = Some(cpu_threads(next_text(&mut args))?);
                next = args.next();
                if next.as_deref() == Some("--numa-policy".as_ref()) {
                    policy = Some(numa_policy(next_text(&mut args))?);
                    next = args.next();
                }
            }
            let pools = cpu_selection(threads, policy)?;
            if next.as_deref() != Some("--tokens".as_ref()) {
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
            let (selection, out, capture) = slice_cli::eval_outputs(&mut args)?;
            if capture.is_some()
                && (gpu_experts
                    || !matches!(mode, WeightMode::Mmap | WeightMode::TrustedMmap)
                    || env::var_os("DAFLASH_QSA_CUBIN").is_some()
                    || env::var_os("DAFLASH_GDN_CUBIN").is_some()
                    || env::var_os("DAFLASH_HC_CUBIN").is_some())
            {
                return Err("--capture-slices requires CPU-only --mmap-weights eval".into());
            }
            let pack = mode.open(&dir, budget)?;
            if let Some(capture) = capture {
                let set = pools.build()?;
                let threads = set.as_ref().map_or(1, |set| set.threads());
                let archive = daflash::cpu::slices::Capture::create(
                    &capture,
                    dir.canonicalize().map_err(|e| e.to_string())?,
                    threads,
                    &ids,
                )?;
                return eval::evaluate_capture(
                    &pack,
                    &ids,
                    selection,
                    out.as_deref(),
                    set.map(|set| set.execution()),
                    archive,
                );
            }
            // Preserve the serial host graph of the GPU fixtures when pool
            // flags are omitted. Explicit counts use the same Runtime bind.
            let gpu_mixer = std::env::var_os("DAFLASH_QSA_CUBIN").is_some()
                || std::env::var_os("DAFLASH_GDN_CUBIN").is_some();
            match (gpu_experts, pools) {
                (true, pools) => {
                    let execution = match pools {
                        CpuSelection::Auto => None,
                        explicit => explicit.build()?.map(|set| set.execution()),
                    };
                    eval::evaluate_with_gpu_experts(
                        &pack,
                        &ids,
                        selection,
                        out.as_deref(),
                        execution,
                    )
                }
                (false, CpuSelection::Auto) if gpu_mixer => {
                    eval::evaluate(&pack, &ids, selection, out.as_deref())
                }
                (false, pools) => match pools.build()? {
                    // One pool set for the whole run, built before the first step.
                    Some(set) => eval::evaluate_with_execution(
                        &pack,
                        &ids,
                        selection,
                        out.as_deref(),
                        set.execution(),
                    ),
                    None => eval::evaluate(&pack, &ids, selection, out.as_deref()),
                },
            }
        }
        "serve" => {
            let (mode, options) = serve_options(&mut args)?;
            let config = match &options.config {
                Some(path) => Some(StartupOptions::load(path).map_err(|error| error.to_string())?),
                None => None,
            };
            let settings = daflash::wire::EffectiveSettings::merge(options.cli, config.as_ref())?;
            let panel = daflash::wire::PanelConfig::resolve(options.panel_listen, config.as_ref())?;
            // The listener binds first and takes the startup shell as its engine, so
            // health answers and requests queue before any model work exists. The
            // numbers the build needs are copied out now: `settings` does not move.
            let (slots, context) = (settings.slot_limit(), settings.context_limit());
            let cubin_dir = config.as_ref().and_then(StartupOptions::hybrid_cubin_dir);
            let use_hybrid = options.check_backend(slots, cubin_dir.is_some())?;
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            let hybrid = use_hybrid
                .then(|| daflash::gpu_experts::HybridOptions::for_serve(cubin_dir))
                .transpose()?;
            let backend = if use_hybrid { "hybrid" } else { "cpu" };
            let state_budget = settings.state_budget_bytes();
            let pools = options.cpu_pools;
            let vision = options
                .vision
                .map(VisionConfig::partition_text_cpus)
                .transpose()?;
            let startup = daflash::serving::startup::Startup::new(
                slots,
                std::time::Duration::from_secs(options.startup_admission_seconds),
            );
            let shell: std::sync::Arc<dyn daflash::request::ChatEngine> = startup.clone();
            let boot =
                daflash::wire::Boot::prepare(settings, options.listen, panel, move |_| Ok(shell))?;
            let inference = boot.inference_addr().map_err(|error| error.to_string())?;
            let panel = boot
                .panel_addr()
                .map(|addr| addr.map_err(|error| error.to_string()))
                .transpose()?;
            match panel {
                Some(panel) => eprintln!(
                    "listening={inference} backend={backend} mode=greedy model={} panel={panel}",
                    daflash::serving::MODEL
                ),
                None => eprintln!(
                    "listening={inference} backend={backend} mode=greedy model={}",
                    daflash::serving::MODEL
                ),
            }
            // One flag stops the listeners and the advisory warmup pass. It is not a
            // readiness phase: a published route keeps answering until it is set.
            let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let warm_cancel = std::sync::Arc::clone(&shutdown);
            // One worker owns the model from here: it opens the pack, checks the
            // route, publishes the counting stage and runs the canary. `text_ready`
            // is printed only after that canary passed.
            let build = std::thread::Builder::new()
                .name("daflash-startup".into())
                .spawn(move || {
                    let ready = mode.open(&dir, budget).and_then(|pack| {
                        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                        if let Some(hybrid) = hybrid {
                            return startup.start_hybrid(
                                pack,
                                context,
                                state_budget,
                                pools,
                                hybrid,
                            );
                        }
                        if let Some(vision) = vision {
                            return startup.start_cpu_vision(
                                pack,
                                slots,
                                context,
                                state_budget,
                                pools,
                                vision,
                            );
                        }
                        match pools {
                            CpuSelection::Serial => {
                                startup.start_cpu(pack, slots, context, state_budget)
                            }
                            CpuSelection::Auto => {
                                startup.start_cpu_auto(pack, slots, context, state_budget)
                            }
                            CpuSelection::Fixed(pools) => {
                                startup.start_cpu_pooled(pack, slots, context, state_budget, pools)
                            }
                        }
                    });
                    match ready {
                        Ok(()) => {
                            eprintln!("text_ready=true");
                            // Readiness is already published, so what is left on this
                            // worker is the finite advisory warmup: no request and no
                            // phase waits for it.
                            startup.warm(&warm_cancel);
                        }
                        Err(error) => {
                            startup.fail();
                            eprintln!("text_ready=false error={error}");
                        }
                    }
                })
                .map_err(|error| error.to_string())?;
            let served = boot.serve(&shutdown);
            let _ = build.join();
            served
        }
        _ => unreachable!(),
    }
}

struct ServeOptions {
    listen: std::net::SocketAddr,
    cli: daflash::wire::CliSettings,
    config: Option<PathBuf>,
    panel_listen: Option<std::net::SocketAddr>,
    startup_admission_seconds: u64,
    /// What the route runs its CPU graph on. The absent flag is the automatic
    /// selection, resolved once on the build worker.
    cpu_pools: CpuSelection,
    gpu_experts: bool,
    vision: Option<VisionConfig>,
}

impl ServeOptions {
    fn check_backend(&self, slots: usize, preset: bool) -> Result<bool, String> {
        let use_hybrid = self.gpu_experts || preset;
        if use_hybrid {
            if self.vision.is_some() {
                return Err(
                    "vision requires the CPU route; disable --gpu-experts and gpu.hybrid".into(),
                );
            }
            if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                return Err("--gpu-experts is available only on Linux x86-64".into());
            }
            if slots != 1 {
                return Err("hybrid serving requires one effective slot".into());
            }
        }
        Ok(use_hybrid)
    }

    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, String> {
        let (mut listen, mut slots, mut context, mut state_budget_mib) = (None, None, None, None);
        let (mut config, mut panel_listen, mut startup_admission) = (None, None, None);
        let (mut projector, mut vision_cores) = (None, None);
        let (mut threads, mut policy) = (None, None);
        let mut gpu_experts = false;
        while let Some(flag) = args.next() {
            if flag == "--gpu-experts" {
                if gpu_experts {
                    return Err(USAGE.into());
                }
                gpu_experts = true;
                continue;
            }
            let v = args
                .next()
                .and_then(|s| s.into_string().ok())
                .ok_or(USAGE)?;
            match flag.to_str() {
                Some("--listen") if listen.is_none() => {
                    listen = Some(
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
                Some("--config") if config.is_none() => config = Some(PathBuf::from(v)),
                Some("--vision-projector") if projector.is_none() && !v.is_empty() => {
                    projector = Some(PathBuf::from(v));
                }
                Some("--vision-cores") if vision_cores.is_none() => {
                    let cores: Vec<usize> = v
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()
                        .map_err(|_| "invalid --vision-cores list")?;
                    vision_cores = Some(cores);
                }
                Some("--startup-admission-seconds") if startup_admission.is_none() => {
                    startup_admission = Some(
                        v.parse::<u64>()
                            .ok()
                            .filter(|seconds| (1..=MAX_STARTUP_ADMISSION_SECONDS).contains(seconds))
                            .ok_or("invalid startup admission wait")?,
                    )
                }
                Some("--panel-listen") if panel_listen.is_none() => {
                    panel_listen = Some(
                        v.parse::<std::net::SocketAddr>()
                            .map_err(|_| "invalid Panel listen address")?,
                    )
                }
                Some("--cpu-threads") if threads.is_none() => threads = Some(cpu_threads(Some(v))?),
                Some("--numa-policy") if policy.is_none() => policy = Some(numa_policy(Some(v))?),
                _ => return Err(USAGE.into()),
            }
        }
        let vision = match (projector, vision_cores) {
            (None, None) => None,
            (Some(projector), Some(cores)) => Some(VisionConfig {
                projector,
                cores,
                max_image_tokens: 88,
            }),
            _ => {
                return Err(
                    "--vision-projector and --vision-cores must be supplied together".into(),
                );
            }
        };
        let listen = listen.ok_or("missing --listen")?;
        if !listen.ip().is_loopback() {
            return Err(USAGE.into());
        }
        Ok(Self {
            listen,
            cli: daflash::wire::CliSettings {
                context_limit: context,
                slot_limit: slots,
                state_budget_mib,
            },
            config,
            panel_listen,
            startup_admission_seconds: startup_admission
                .unwrap_or(DEFAULT_STARTUP_ADMISSION_SECONDS),
            cpu_pools: cpu_selection(threads, policy)?,
            gpu_experts,
            vision,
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

    fn parse(flags: &[&str]) -> Result<ServeOptions, String> {
        ServeOptions::parse(flags.iter().map(OsString::from))
    }

    fn settings(
        flags: &[&str],
        config: Option<&StartupOptions>,
    ) -> Result<daflash::wire::EffectiveSettings, String> {
        daflash::wire::EffectiveSettings::merge(parse(flags)?.cli, config)
    }

    #[test]
    fn merged_settings_default_the_pool_and_accept_an_explicit_lower_cap() {
        let base = ["--context", "1024", "--listen", "127.0.0.1:0"];
        let defaults = settings(&base, None).unwrap();
        assert_eq!(defaults.slot_limit(), 4);
        assert_eq!(
            defaults.state_budget_bytes(),
            daflash::serving::DEFAULT_STATE_BUDGET_MIB << 20
        );
        for invalid in ["0", "18446744073709551615", "-1"] {
            let mut args = base.to_vec();
            args.extend(["--state-budget-mib", invalid]);
            assert!(settings(&args, None).is_err());
        }
        let mut explicit = base.to_vec();
        explicit.extend(["--slots", "1"]);
        assert_eq!(settings(&explicit, None).unwrap().slot_limit(), 1);
        explicit.extend(["--slots", "2"]);
        assert!(parse(&explicit).is_err());
    }

    #[test]
    fn cli_numbers_win_over_yaml_and_either_source_may_name_the_context() {
        let config = StartupOptions::from_bytes(
            b"profiles:\n  context_limit: 2048\nslots:\n  limit: 2\nscheduler:\n  state_budget_mib: 512\ndaflash_meta:\n  revision: 7\n",
        )
        .unwrap();
        let from_yaml = settings(&["--listen", "127.0.0.1:0"], Some(&config)).unwrap();
        assert_eq!(from_yaml.context_limit(), 2048);
        assert_eq!(from_yaml.slot_limit(), 2);
        assert_eq!(from_yaml.state_budget_mib(), 512);
        assert_eq!(from_yaml.revision(), 7);
        let overridden = settings(
            &[
                "--listen",
                "127.0.0.1:0",
                "--context",
                "64",
                "--slots",
                "3",
                "--state-budget-mib",
                "256",
            ],
            Some(&config),
        )
        .unwrap();
        assert_eq!(overridden.context_limit(), 64);
        assert_eq!(overridden.slot_limit(), 3);
        assert_eq!(overridden.state_budget_mib(), 256);
        // Neither source names a context: the merged startup has no default.
        assert!(settings(&["--listen", "127.0.0.1:0"], None).is_err());
        assert!(
            settings(
                &["--listen", "127.0.0.1:0"],
                Some(&StartupOptions::default())
            )
            .is_err()
        );
    }

    #[test]
    fn serve_hybrid_is_explicit_and_single_slot() {
        let default = parse(&["--listen", "127.0.0.1:0"]).unwrap();
        assert!(!default.gpu_experts);
        assert!(!default.check_backend(4, false).unwrap());
        assert!(default.check_backend(4, true).is_err());
        assert_eq!(
            default.check_backend(1, true).is_ok(),
            cfg!(all(target_os = "linux", target_arch = "x86_64"))
        );
        let hybrid = parse(&["--gpu-experts", "--listen", "127.0.0.1:0", "--slots", "1"]).unwrap();
        assert!(hybrid.gpu_experts);
        assert!(hybrid.check_backend(2, false).is_err());
        assert_eq!(
            hybrid.check_backend(1, false).is_ok(),
            cfg!(all(target_os = "linux", target_arch = "x86_64"))
        );
        assert!(parse(&["--listen", "127.0.0.1:0", "--gpu-experts", "--gpu-experts"]).is_err());
    }

    #[test]
    fn serve_vision_requires_cpu_with_either_hybrid_selector() {
        let args = [
            "--listen",
            "127.0.0.1:0",
            "--vision-projector",
            "mmproj-F16.gguf",
            "--vision-cores",
            "31",
        ];
        let vision = parse(&args).unwrap();
        assert!(!vision.check_backend(1, false).unwrap());
        let error = "vision requires the CPU route; disable --gpu-experts and gpu.hybrid";
        assert_eq!(vision.check_backend(1, true).unwrap_err(), error);
        let explicit = parse(&[args.as_slice(), &["--gpu-experts"]].concat()).unwrap();
        assert_eq!(explicit.check_backend(1, false).unwrap_err(), error);
    }

    #[test]
    fn serve_flags_name_the_config_file_and_an_opt_in_panel_listener() {
        let options = parse(&[
            "--listen",
            "127.0.0.1:0",
            "--config",
            "daflash.yaml",
            "--panel-listen",
            "127.0.0.1:8765",
        ])
        .unwrap();
        assert_eq!(options.config.as_deref(), Some(Path::new("daflash.yaml")));
        assert_eq!(
            options.panel_listen,
            Some("127.0.0.1:8765".parse().unwrap())
        );
        // A hostname is not a numeric listener, and each flag appears once.
        assert!(parse(&["--listen", "localhost:0"]).is_err());
        assert!(
            parse(&[
                "--listen",
                "127.0.0.1:0",
                "--panel-listen",
                "localhost:8765"
            ])
            .is_err()
        );
        assert!(parse(&["--listen", "127.0.0.1:0", "--config", "a", "--config", "b",]).is_err());
    }

    #[test]
    fn cpu_pool_flags_are_one_opt_in_and_one_is_the_serial_route() {
        let base = ["--listen", "127.0.0.1:0", "--context", "8"];
        let pools = |flags: &[&str]| {
            let mut args = base.to_vec();
            args.extend(flags);
            parse(&args).map(|options| options.cpu_pools)
        };
        let fixed = |flags: &[&str]| match pools(flags).unwrap() {
            CpuSelection::Fixed(config) => config,
            other => panic!("{flags:?} selected {other:?}"),
        };
        // No flag: every runnable CPU, resolved once at build against the live
        // topology rather than here.
        assert_eq!(pools(&[]).unwrap(), CpuSelection::Auto);
        let config = fixed(&["--cpu-threads", "6"]);
        assert_eq!((config.threads(), config.policy()), (6, NumaPolicy::Local));
        // One thread is the serial route exactly, so it needs no topology and a
        // well-formed policy beside it is inert.
        for flags in [
            &["--cpu-threads", "1"][..],
            &["--cpu-threads", "1", "--numa-policy", "spread"][..],
            &["--numa-policy", "spread", "--cpu-threads", "1"][..],
        ] {
            assert_eq!(pools(flags).unwrap(), CpuSelection::Serial, "{flags:?}");
        }
        // The policy may precede or follow the count it describes.
        for flags in [
            &["--numa-policy", "spread", "--cpu-threads", "6"][..],
            &["--cpu-threads", "6", "--numa-policy", "spread"][..],
        ] {
            assert_eq!(fixed(flags).policy(), NumaPolicy::Spread);
        }
        // A policy describes a pool, so it is not a configuration of its own,
        // and every flag keeps one value.
        for invalid in [
            &["--numa-policy", "local"][..],
            &["--cpu-threads", "0"][..],
            &["--cpu-threads", "1025"][..],
            &["--cpu-threads", "-1"][..],
            &["--cpu-threads", "x"][..],
            &["--cpu-threads", "4", "--cpu-threads", "4"][..],
            &[
                "--numa-policy",
                "local",
                "--numa-policy",
                "spread",
                "--cpu-threads",
                "4",
            ][..],
            &["--cpu-threads", "4", "--numa-policy", "any"][..],
        ] {
            assert!(pools(invalid).is_err(), "{invalid:?} was accepted");
        }
    }

    #[test]
    fn eval_pools_follow_the_weight_mode_and_accept_an_explicit_gpu_pair() {
        let cli = |flags: &[&str]| run(flags.iter().map(OsString::from));
        let prefix = ["eval", "absent", "--weight-budget-gib", "100"];
        let with = |flags: &[&str]| {
            let mut args = prefix.to_vec();
            args.extend(flags);
            cli(&args)
        };
        // Every accepted shape parses through to the pack open, which fails
        // only because this directory holds no shards: an absent count selects
        // the automatic route, one thread the serial route, and an explicit
        // count its pool.
        for flags in [
            &["--tokens", "1"][..],
            &["--gpu-experts", "--tokens", "1"][..],
            &["--gpu-experts", "--cpu-threads", "1", "--tokens", "1"][..],
            &[
                "--gpu-experts",
                "--cpu-threads",
                "4",
                "--numa-policy",
                "local",
                "--tokens",
                "1",
            ][..],
            &["--cpu-threads", "1", "--tokens", "1"][..],
            &[
                "--cpu-threads",
                "1",
                "--numa-policy",
                "spread",
                "--tokens",
                "1",
            ][..],
            &["--cpu-threads", "4", "--tokens", "1"][..],
            &[
                "--cpu-threads",
                "4",
                "--numa-policy",
                "spread",
                "--tokens",
                "1",
            ][..],
        ] {
            assert_ne!(with(flags).unwrap_err(), USAGE, "{flags:?}");
        }
        // A policy needs its own count, and flags keep their position.
        for flags in [
            &["--gpu-experts", "--numa-policy", "local", "--tokens", "1"][..],
            &["--cpu-threads", "4", "--gpu-experts", "--tokens", "1"][..],
            &["--numa-policy", "local", "--tokens", "1"][..],
            &["--tokens", "1", "--cpu-threads", "4"][..],
        ] {
            assert_eq!(with(flags).unwrap_err(), USAGE, "{flags:?}");
        }
        // An impossible count names itself instead of restating the usage.
        assert_eq!(
            with(&["--cpu-threads", "0", "--tokens", "1"]).unwrap_err(),
            "--cpu-threads must be 1..=1024"
        );
    }

    #[test]
    fn startup_admission_wait_is_optional_and_bounded() {
        let base = ["--listen", "127.0.0.1:0", "--context", "8"];
        let default = parse(&base).unwrap().startup_admission_seconds;
        assert_eq!(default, DEFAULT_STARTUP_ADMISSION_SECONDS);
        for seconds in ["1", "120", "600"] {
            let mut args = base.to_vec();
            args.extend(["--startup-admission-seconds", seconds]);
            let parsed = parse(&args).unwrap().startup_admission_seconds;
            assert_eq!(parsed, seconds.parse::<u64>().unwrap());
        }
        for invalid in ["0", "601", "-1", "1s"] {
            let mut args = base.to_vec();
            args.extend(["--startup-admission-seconds", invalid]);
            assert!(parse(&args).is_err(), "{invalid} was accepted");
        }
        let mut repeated = base.to_vec();
        repeated.extend([
            "--startup-admission-seconds",
            "5",
            "--startup-admission-seconds",
            "6",
        ]);
        assert!(parse(&repeated).is_err());
    }

    #[test]
    fn weight_mode_follows_the_budget_and_rejects_a_second_flag() {
        let mode = |flags: &[&str]| weight_mode(&mut flags.iter().map(OsString::from));
        for (flag, expected) in [
            ("--mmap-weights", WeightMode::Mmap),
            ("--snapshot-weights", WeightMode::Snapshot),
        ] {
            assert_eq!(
                mode(&[flag, "--tokens"]).unwrap(),
                (expected, Some(OsString::from("--tokens")))
            );
            assert_eq!(
                mode(&[flag, "--listen"]).unwrap(),
                (expected, Some(OsString::from("--listen")))
            );
        }
        // `--trust-weights` is a modifier of the mapped mode and must follow it
        // directly; the caller still receives the next flag it owns.
        assert_eq!(
            mode(&["--mmap-weights", "--trust-weights", "--tokens"]).unwrap(),
            (WeightMode::TrustedMmap, Some(OsString::from("--tokens")))
        );
        // An omitted flag leaves the automatic choice, and any other flag is
        // handed back untouched to the caller that owns it.
        assert_eq!(
            mode(&["--tokens"]).unwrap(),
            (WeightMode::Auto, Some(OsString::from("--tokens")))
        );
        assert_eq!(mode(&[]).unwrap(), (WeightMode::Auto, None));
        // Trust is never a mode of its own; the caller refuses it in this position.
        assert_eq!(
            mode(&["--trust-weights", "--tokens"]).unwrap(),
            (WeightMode::Auto, Some(OsString::from("--trust-weights")))
        );
        assert_eq!(
            mode(&["--snapshot-weights", "--trust-weights"]).unwrap(),
            (
                WeightMode::Snapshot,
                Some(OsString::from("--trust-weights"))
            )
        );
        // Both explicit modes in the one position they may occupy are a
        // contradiction, including the same flag twice or one after the modifier.
        for both in [
            &["--mmap-weights", "--snapshot-weights"][..],
            &["--snapshot-weights", "--mmap-weights"][..],
            &["--mmap-weights", "--mmap-weights"][..],
            &["--mmap-weights", "--trust-weights", "--snapshot-weights"][..],
            &["--mmap-weights", "--trust-weights", "--mmap-weights"][..],
        ] {
            assert_eq!(mode(both).unwrap_err(), USAGE);
        }
    }

    #[test]
    fn serve_route_accepts_both_explicit_modes_and_rejects_the_wrong_position() {
        let serve = |flags: &[&str]| serve_options(&mut flags.iter().map(OsString::from));
        let base = ["--listen", "127.0.0.1:0", "--context", "8"];
        for (flag, expected) in [
            (None, WeightMode::Auto),
            (Some("--mmap-weights"), WeightMode::Mmap),
            (Some("--snapshot-weights"), WeightMode::Snapshot),
            (
                Some("--mmap-weights --trust-weights"),
                WeightMode::TrustedMmap,
            ),
        ] {
            let mut flags = flag
                .map(|flag| flag.split(' ').collect::<Vec<_>>())
                .unwrap_or_default();
            flags.extend(base);
            let (mode, options) = serve(&flags).unwrap();
            assert_eq!(mode, expected);
            assert_eq!(options.cli.context_limit, Some(8));
        }
        let mut duplicated = vec!["--mmap-weights", "--snapshot-weights"];
        duplicated.extend(base);
        assert!(matches!(serve(&duplicated), Err(e) if e == USAGE));
        // A mode flag anywhere but directly after the budget is not a mode flag,
        // and trust without the mapped mode it modifies is not accepted either.
        assert!(serve(&["--context", "8", "--snapshot-weights"]).is_err());
        assert!(serve(&["--snapshot-weights", "--trust-weights"]).is_err());
        assert!(serve(&["--trust-weights", "--listen", "127.0.0.1:0"]).is_err());
        assert!(serve(&["--mmap-weights", "--tokens", "--listen", "127.0.0.1:0"]).is_err());
    }

    #[test]
    fn eval_accepts_trust_only_directly_after_the_mapped_mode() {
        let cli = |flags: &[&str]| run(flags.iter().map(OsString::from));
        let prefix = ["eval", "absent", "--weight-budget-gib", "100"];
        let with = |flags: &[&str]| {
            let mut args = prefix.to_vec();
            args.extend(flags);
            cli(&args)
        };
        // The accepted shape parses through to the pack open, which fails only
        // because this directory holds no shards.
        let reached = with(&["--mmap-weights", "--trust-weights", "--tokens", "1"]).unwrap_err();
        assert_ne!(reached, USAGE);
        // Trust is not a mode of its own, and not a modifier of the snapshot mode.
        assert_eq!(
            with(&["--trust-weights", "--tokens", "1"]).unwrap_err(),
            USAGE
        );
        assert_eq!(
            with(&["--snapshot-weights", "--trust-weights", "--tokens", "1"]).unwrap_err(),
            USAGE
        );
    }

    #[test]
    fn inspect_still_takes_no_weight_mode() {
        let cli = |flags: &[&str]| run(flags.iter().map(OsString::from));
        for flags in [
            vec!["--mmap-weights"],
            vec!["--snapshot-weights"],
            vec!["--mmap-weights", "--trust-weights"],
            vec!["--trust-weights"],
        ] {
            let mut args = vec!["inspect", "absent", "--weight-budget-gib", "100"];
            args.extend(flags);
            assert_eq!(cli(&args).unwrap_err(), USAGE);
        }
    }
}
