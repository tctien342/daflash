//! Asset-dependent verification against the pinned C++ reference.
//!
//! `TeacherForcing` compares every checkpoint the pinned `qwen3vl` graph emits
//! against a capture in `DAFLASH_TRACE_DIR`: one raw little-endian `f32` buffer
//! per site, named as the reference names it, with the manifest of expected
//! shapes in `shapes.txt`. When teacher forcing is requested it also substitutes
//! the reference value, so each operator runs on exact inputs.
//!
//! The comparison is strict on purpose: a missing capture, an unexpected shape,
//! a byte length that is not exactly the tensor size, a non-finite value or a
//! relative L2 error above [`GATE`] fails the fixture.

mod text;

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use super::{
    CancelToken, Exec, Limits, Pool, PoolConfig, Projector, Tap, VisionError, encode_with,
    gguf::PROJ_DIM, pool::Team, tap::Site,
};

/// Operator comparison gate of this milestone.
const GATE: f64 = 1e-5;

pub(super) struct TeacherForcing {
    directory: PathBuf,
    shapes: BTreeMap<String, Vec<usize>>,
    substitute: bool,
    compared: usize,
    worst: f64,
    failures: Vec<String>,
}

impl TeacherForcing {
    fn new(directory: &Path, substitute: bool) -> Result<Self, String> {
        let manifest = fs::read_to_string(directory.join("shapes.txt"))
            .map_err(|error| format!("{}: {error}", directory.join("shapes.txt").display()))?;
        let mut shapes = BTreeMap::new();
        for line in manifest.lines().filter(|line| !line.trim().is_empty()) {
            let mut fields = line.split_whitespace();
            let name = fields.next().ok_or("empty manifest line")?;
            let _op = fields.next().ok_or("manifest line without an operator")?;
            let mut shape = Vec::new();
            for field in fields {
                shape.push(
                    field
                        .parse::<usize>()
                        .map_err(|_| format!("{name}: {line}"))?,
                );
            }
            if shapes.insert(name.to_owned(), shape).is_some() {
                return Err(format!("duplicate reference checkpoint: {name}"));
            }
        }
        if shapes.is_empty() {
            return Err("the reference manifest is empty".into());
        }
        Ok(Self {
            directory: directory.to_path_buf(),
            shapes,
            substitute,
            compared: 0,
            worst: 0.0,
            failures: Vec::new(),
        })
    }

    /// One line per run: the compared count, the worst error and any failure.
    fn finish(self) -> Result<String, String> {
        let mut summary = format!(
            "{} of {} checkpoints compared, worst rel_l2 {:.3e}",
            self.compared,
            self.shapes.len(),
            self.worst
        );
        if self.compared != self.shapes.len() {
            summary.push_str(&format!(
                "\n  {} capture(s) never compared",
                self.shapes.len() - self.compared
            ));
        }
        for failure in &self.failures {
            summary.push_str("\n  ");
            summary.push_str(failure);
        }
        if self.failures.is_empty() && self.compared == self.shapes.len() {
            Ok(summary)
        } else {
            Err(summary)
        }
    }
}

impl Tap for TeacherForcing {
    /// The comparison needs whole attention tensors; the release path never
    /// materializes them.
    fn materializes(&self) -> bool {
        true
    }

    fn observe(&mut self, site: Site, shape: &[usize], data: &[f32]) -> Option<Vec<f32>> {
        let label = site.label();
        let Some(expected) = self.shapes.get(&label) else {
            self.failures
                .push(format!("{label}: not in the reference manifest"));
            return None;
        };
        if !same_shape(expected, shape) {
            self.failures
                .push(format!("{label}: shape {shape:?}, reference {expected:?}"));
            return None;
        }
        let elements: usize = expected.iter().product();
        if elements != data.len() {
            self.failures.push(format!(
                "{label}: {elements} reference values, {} produced",
                data.len()
            ));
            return None;
        }
        let bytes = match fs::read(self.directory.join(format!("{label}.f32le"))) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.failures.push(format!("{label}: {error}"));
                return None;
            }
        };
        if bytes.len() != elements * 4 {
            self.failures.push(format!(
                "{label}: {} captured bytes, expected {}",
                bytes.len(),
                elements * 4
            ));
            return None;
        }
        let reference: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if reference.iter().any(|value| !value.is_finite()) {
            self.failures
                .push(format!("{label}: non-finite reference value"));
            return None;
        }
        if data.iter().any(|value| !value.is_finite()) {
            self.failures
                .push(format!("{label}: non-finite produced value"));
            return None;
        }
        let mut max_abs = 0f32;
        let mut squared = 0f64;
        let mut reference_squared = 0f64;
        for (value, reference) in data.iter().zip(&reference) {
            let difference = (f64::from(*value) - f64::from(*reference)).abs();
            max_abs = max_abs.max(difference as f32);
            squared += difference * difference;
            reference_squared += f64::from(*reference) * f64::from(*reference);
        }
        let relative = if reference_squared > 0.0 {
            (squared / reference_squared).sqrt()
        } else {
            squared.sqrt()
        };
        self.worst = self.worst.max(relative);
        if relative > GATE {
            self.failures.push(format!(
                "{label}: rel_l2 {relative:.3e} max_abs {max_abs:.3e} exceeds {GATE:.0e}"
            ));
        }
        // Even a failed operator supplies the next operator's exact operands.
        self.compared += 1;
        self.substitute.then_some(reference)
    }
}

/// The reference manifest lists four dimensions; a shape without trailing unit
/// axes is the same tensor.
fn same_shape(reference: &[usize], produced: &[usize]) -> bool {
    let width = reference.len().max(produced.len());
    (0..width).all(|index| {
        reference.get(index).copied().unwrap_or(1) == produced.get(index).copied().unwrap_or(1)
    })
}

fn write_values(path: &Path, values: &[f32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes)
}

fn variable(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this fixture"))
}

fn number(name: &str) -> usize {
    variable(name)
        .parse()
        .unwrap_or_else(|_| panic!("{name} is not a number"))
}

fn fixture_config() -> PoolConfig {
    let mut config = PoolConfig::default();
    if let Ok(cores) = std::env::var("DAFLASH_VISION_CORES") {
        config.cores = cores
            .split(',')
            .map(|n| n.parse().expect("valid CPU ID"))
            .collect();
        config.threads = config.cores.len();
    }
    config
}

fn optional(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

/// The project fixture: `a.rgb`/`b.rgb` at 397x277 with an explicit 64..96
/// token budget, which resolves to 352x256 and 88 tokens.
///
/// Untraced run, release path, writes `embeddings.f32le` and `key.txt`:
///
/// ```text
/// DAFLASH_MMPROJ=.../mmproj-F16.gguf DAFLASH_RGB=.../a.rgb \
/// DAFLASH_RGB_WIDTH=397 DAFLASH_RGB_HEIGHT=277 \
/// DAFLASH_MIN_TOKENS=64 DAFLASH_MAX_TOKENS=96 DAFLASH_OUT_DIR=.../rust \
/// cargo test --offline --locked --lib vision::reference -- --ignored --nocapture
/// ```
///
/// Comparison run against the pinned capture, adding `DAFLASH_TRACE_DIR`, and
/// teacher forcing with `DAFLASH_TEACHER_FORCING=1`.
#[test]
#[ignore = "needs the pinned mmproj-F16.gguf and a raw RGB fixture"]
fn pinned_fixture_encodes() {
    let model = PathBuf::from(variable("DAFLASH_MMPROJ"));
    let pixels = fs::read(variable("DAFLASH_RGB")).expect("read the RGB fixture");
    let (width, height) = (number("DAFLASH_RGB_WIDTH"), number("DAFLASH_RGB_HEIGHT"));
    let limits = Limits {
        min_tokens: number("DAFLASH_MIN_TOKENS") as u32,
        max_tokens: number("DAFLASH_MAX_TOKENS") as u32,
    };
    let cancel = CancelToken::new();
    let team = Team::default();
    let exec = Exec {
        team: &team,
        cancel: &cancel,
        shutdown: None,
    };
    let trace = optional("DAFLASH_TRACE_DIR");
    let teacher_forcing = std::env::var_os("DAFLASH_TEACHER_FORCING").is_some();
    let embedding = match &trace {
        Some(directory) => {
            let projector = Projector::open(&model).unwrap_or_else(|error| panic!("{error}"));
            let mut tap = TeacherForcing::new(directory, teacher_forcing)
                .unwrap_or_else(|error| panic!("{error}"));
            let embedding =
                encode_with(&projector, &pixels, width, height, limits, &exec, &mut tap)
                    .unwrap_or_else(|error| panic!("{error}"));
            println!(
                "{}",
                tap.finish()
                    .unwrap_or_else(|failures| panic!("reference mismatch:\n{failures}"))
            );
            embedding
        }
        None => {
            let pool = Pool::open(model, fixture_config());
            pool.unwrap()
                .submit(pixels, width, height, limits)
                .unwrap()
                .wait()
                .unwrap()
        }
    };
    assert_eq!(
        embedding.values.len(),
        embedding.grid.tokens() * PROJ_DIM,
        "embedding length does not match {} tokens",
        embedding.grid.tokens()
    );
    assert!(embedding.values.iter().all(|value| value.is_finite()));
    let directory = PathBuf::from(variable("DAFLASH_OUT_DIR"));
    fs::create_dir_all(&directory).expect("create the output directory");
    write_values(&directory.join("embeddings.f32le"), &embedding.values)
        .expect("write the embeddings");
    fs::write(directory.join("key.txt"), embedding.key.hex()).expect("write the key");
    println!(
        "key {} grid {}x{} tokens {}",
        embedding.key.hex(),
        embedding.grid.width,
        embedding.grid.height,
        embedding.grid.tokens()
    );
}

/// Matched M1/M2 comparison: one fixture, one warm-up, five measured encodes.
#[test]
#[ignore = "needs the pinned mmproj-F16.gguf and explicit benchmark admission"]
fn matched_timing() {
    let pixels = fs::read(variable("DAFLASH_RGB")).expect("read RGB8 fixture");
    let (width, height) = (number("DAFLASH_RGB_WIDTH"), number("DAFLASH_RGB_HEIGHT"));
    let limits = Limits {
        min_tokens: number("DAFLASH_MIN_TOKENS") as u32,
        max_tokens: number("DAFLASH_MAX_TOKENS") as u32,
    };
    let expected = super::plan(&pixels, width, height, limits).unwrap().grid;
    let path = PathBuf::from(variable("DAFLASH_MMPROJ"));
    let start = std::time::Instant::now();
    let pool = Pool::open(path, fixture_config()).unwrap();
    println!(
        "vision-load-ms {:.6}",
        start.elapsed().as_secs_f64() * 1000.0
    );
    use std::io::BufRead;
    let interactive = std::env::var("DAFLASH_VISION_TIMING").as_deref() == Ok("interactive");
    let input = std::io::stdin();
    let iterations: Box<dyn Iterator<Item = ()>> = if interactive {
        Box::new(
            input
                .lock()
                .lines()
                .map(|line| assert_eq!(line.unwrap(), "encode")),
        )
    } else {
        Box::new(std::iter::repeat_n((), 6))
    };
    for (i, ()) in iterations.enumerate() {
        let image = pixels.clone();
        let start = std::time::Instant::now();
        let embedding = pool
            .submit(image, width, height, limits)
            .unwrap()
            .wait()
            .unwrap();
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(embedding.grid, expected);
        assert_eq!(embedding.values.len(), expected.tokens() * PROJ_DIM);
        assert!(embedding.values.iter().all(|x| x.is_finite()));
        if interactive || i > 0 {
            println!("vision-ms {} {elapsed:.6}", expected.tokens());
        }
    }
}

/// Bench-only persistent process. Each input line is an image side in pixels.
/// Emits latency for one synchronous queue submission with warm weights.
#[test]
#[ignore = "needs the pinned mmproj-F16.gguf and explicit benchmark admission"]
#[cfg(target_os = "linux")]
fn benchmark_fixture() {
    use std::io::BufRead;
    let pool = Pool::open(PathBuf::from(variable("DAFLASH_MMPROJ")), fixture_config()).unwrap();
    println!("vision-ready");
    let mut fixture = Vec::new();
    let mut fixture_side = 0;
    for line in std::io::stdin().lock().lines() {
        let side: usize = line.unwrap().parse().expect("pixel side");
        assert!([256, 512, 1024, 2048].contains(&side));
        let tokens = side * side / (32 * 32);
        if fixture_side != side {
            fixture = (0..side * side * 3)
                .map(|i| {
                    let x = i / 3 % side;
                    let y = i / 3 / side;
                    (x * 13 + y * 17 + (i % 3) * 29 + x * y / 61) as u8
                })
                .collect::<Vec<u8>>();
            fixture_side = side;
        }
        let image = fixture.clone();
        let start = monotonic_ns();
        let limits = Limits {
            min_tokens: tokens as u32,
            max_tokens: tokens as u32,
        };
        let embedding = pool
            .submit(image, side, side, limits)
            .unwrap()
            .wait()
            .unwrap();
        let end = monotonic_ns();
        assert_eq!(embedding.values.len(), tokens * PROJ_DIM);
        assert!(embedding.values.iter().all(|x| x.is_finite()));
        println!("vision-sample {tokens} {start} {end}");
    }
}

#[cfg(target_os = "linux")]
fn monotonic_ns() -> u64 {
    // SAFETY: clock_gettime initializes the timespec on success. CLOCK_MONOTONIC
    // is also the clock used by the Python harness for decode completion stamps.
    unsafe {
        let mut time = std::mem::MaybeUninit::uninit();
        assert_eq!(
            libc::clock_gettime(libc::CLOCK_MONOTONIC, time.as_mut_ptr()),
            0
        );
        let time = time.assume_init();
        time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
    }
}

#[test]
fn the_comparison_rejects_a_missing_wrong_or_short_capture() {
    let directory = std::env::temp_dir().join(format!("daflash-vision-tap-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join("shapes.txt"),
        "ln1-3 NORM 4 1 1 1\nln1-4 NORM 4 1 1 1\nln1-5 NORM 4 1 1 1\n",
    )
    .unwrap();
    let produced = [1.0f32, -2.5, 3.5, 0.25];
    write_values(&directory.join("ln1-3.f32le"), &produced).unwrap();
    // Four values plus one trailing byte.
    fs::write(
        directory.join("ln1-4.f32le"),
        [1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 0],
    )
    .unwrap();
    let mut tap = TeacherForcing::new(&directory, true).unwrap();
    assert_eq!(
        tap.observe(Site::block("ln1", 3), &[4], &produced),
        Some(produced.to_vec())
    );
    assert!(
        tap.observe(Site::block("ln1", 4), &[4], &produced)
            .is_none()
    );
    assert!(
        tap.observe(Site::block("ln1", 6), &[4], &produced)
            .is_none()
    );
    // A shape that disagrees with the manifest is rejected.
    assert!(
        tap.observe(Site::block("ln1", 5), &[2, 2], &produced)
            .is_none()
    );
    let failures = tap.finish().unwrap_err();
    assert!(failures.contains("ln1-4"), "{failures}");
    assert!(failures.contains("ln1-6"), "{failures}");
    assert!(failures.contains("ln1-5"), "{failures}");
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn trailing_unit_axes_are_the_same_shape() {
    assert!(same_shape(&[1152, 352, 1, 1], &[1152, 352]));
    assert!(same_shape(&[72, 16, 352, 1], &[72, 16, 352]));
    assert!(!same_shape(&[352, 1152, 1, 1], &[22, 16, 1152]));
    assert!(!same_shape(&[1152, 352, 1, 1], &[352, 1152]));
}

/// Cancellation is polled between blocks, so a cancelled request stops early
/// without publishing an embedding.
#[test]
fn cancellation_is_reported() {
    let cancel = CancelToken::new();
    assert!(cancel.check().is_ok());
    cancel.cancel();
    assert!(cancel.is_cancelled());
    assert!(matches!(cancel.check(), Err(VisionError::Cancelled)));
}
