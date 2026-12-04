//! MOD-05 M2: the two-card Qwen4 decode witness.
//!
//! Runs the frozen prompt's tokens one at a time through [`Qwen4Session`] and writes every
//! step's whole vocabulary row to `DAFLASH_QWEN4_LOGITS_FILE` as f32le, one row per token in
//! prompt order, for the QA scorer to compare against its own golden. The session supplies
//! nothing but the row itself: no golden is read or assumed here, and no score is computed.
//!
//! Timing is the step alone. The upload, the images, the PLE reader and the output file are
//! opened before the first token, and each row's write happens after that step's clock stops.
//!
//! The output file is created fresh (`create_new`), so a rerun cannot silently append to or
//! overwrite an accepted comparison.
//!
//! Run only under `gpu-batch`, which holds the card lease and sets
//! `DAFLASH_GPU_LEASE=gpu-batch:<submitting scope>`, with:
//!
//! - `DAFLASH_QWEN4_PACK`: the pinned split 1;
//! - `DAFLASH_QWEN4_TOKENS_FILE`: the frozen prompt's token ids, comma or whitespace separated;
//! - `DAFLASH_QWEN4_LOGITS_FILE`: **the output** the step rows are written to; must not exist;
//! - `DAFLASH_QWEN4_CUBIN_{STATE,TAIL,PROJECTION}`: the three SM120 cubins;
//! - `DAFLASH_QWEN4_TEST_UUIDS`: the two cards, in the order the split is placed on them (the
//!   same variable the upload witness uses).
//!
//! ```sh
//! cargo test --offline --locked --release --lib -- --ignored --nocapture qwen4_session_decode
//! ```
//!
//! Split 2 is the split-1 path's own sibling, derived from its file name: the pinned pack is
//! two files and the PLE table is in the second one.
use crate::{gpu_experts::Qwen4Session, qwen4_plan::MAX_TOKENS};
use std::{
    env, fs,
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

/// The two split names the pinned pack uses.
const SPLIT1_SUFFIX: &str = "-00001-of-00002.gguf";
const SPLIT2_SUFFIX: &str = "-00002-of-00002.gguf";
/// Room for a few rows of the write buffer, which keeps the output file off the timed path.
const WRITE_BUFFER: usize = 1 << 20;

#[test]
#[ignore = "requires both SM120 cards under gpu-batch, the pinned pack and a fresh logits output"]
fn qwen4_session_decode() {
    // `gpu-batch` sets this to `gpu-batch:<submitting scope>` and strips it from the parent
    // environment, so a value here means the batch itself started this process.
    let lease =
        env::var("DAFLASH_GPU_LEASE").unwrap_or_else(|_| refuse("run this under gpu-batch"));
    if !lease.starts_with("gpu-batch:") || lease.len() == "gpu-batch:".len() {
        refuse(&format!(
            "the card lease is {lease}, not a gpu-batch window"
        ));
    }
    let pack = path("DAFLASH_QWEN4_PACK");
    let split2 = sibling(&pack);
    let tokens = tokens(path("DAFLASH_QWEN4_TOKENS_FILE"));
    assert!(
        !tokens.is_empty() && tokens.len() <= MAX_TOKENS,
        "the frozen prompt is {} tokens, the short path holds 1..={MAX_TOKENS}",
        tokens.len()
    );
    let images = [
        path("DAFLASH_QWEN4_CUBIN_STATE"),
        path("DAFLASH_QWEN4_CUBIN_TAIL"),
        path("DAFLASH_QWEN4_CUBIN_PROJECTION"),
    ];
    let images = [
        images[0].as_path(),
        images[1].as_path(),
        images[2].as_path(),
    ];
    let cards = cards();
    let output = env::var_os("DAFLASH_QWEN4_LOGITS_FILE")
        .unwrap_or_else(|| refuse("DAFLASH_QWEN4_LOGITS_FILE must name the output to create"));
    let output = PathBuf::from(output);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output)
        .unwrap_or_else(|error| {
            refuse(&format!(
                "{}: {error} (this witness never overwrites an accepted logits file)",
                output.display()
            ))
        });
    let mut rows = BufWriter::with_capacity(WRITE_BUFFER, file);

    let opened = Instant::now();
    let mut session = Qwen4Session::open(&pack, &split2, images, cards, tokens.len())
        .unwrap_or_else(|error| refuse(&format!("open: {error}")));
    let open_s = opened.elapsed().as_secs_f64();
    let vocab = session.config().vocab_size as usize;
    let mut encoded = vec![0u8; vocab * 4];

    let mut wall_ns: u128 = 0;
    for (position, &token) in tokens.iter().enumerate() {
        let started = Instant::now();
        let row = match session.step(token) {
            Ok(row) => row,
            Err(error) => refuse(&format!("step {position} (token {token}): {error}")),
        };
        wall_ns += started.elapsed().as_nanos();
        // The row is this step's whole vocabulary in f32le, written after the clock stopped.
        for (word, value) in encoded.chunks_exact_mut(4).zip(row) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        if let Err(error) = rows.write_all(&encoded) {
            refuse(&format!("{}: {error}", output.display()));
        }
        let best = argmax(row);
        println!(
            "qwen4_step pos={position} token={token} argmax={best} logit={:.6}",
            row[best],
        );
    }
    if let Err(error) = rows.flush() {
        refuse(&format!("{}: {error}", output.display()));
    }
    drop(rows);
    let written = fs::metadata(&output)
        .unwrap_or_else(|error| refuse(&format!("{}: {error}", output.display())))
        .len();
    assert_eq!(
        written,
        (tokens.len() * vocab * 4) as u64,
        "{} does not hold one f32le row per token",
        output.display()
    );
    let stats = session.stats();
    println!(
        "eval_pass mode=token_by_token chunk=1 tokens={} wall_ns={wall_ns} lease={lease} \
         open_s={open_s:.3} launches={} state_bytes={} handoff_bytes={} ple_rows={} ple_bytes={} \
         vocab={vocab} logits={}",
        tokens.len(),
        stats.launches,
        stats.state_bytes,
        stats.handoff_bytes,
        stats.ple_rows,
        stats.ple_bytes,
        output.display(),
    );
    session
        .close()
        .unwrap_or_else(|error| refuse(&format!("close: {error}")));
}

/// The row's own argmax: this step's greedy token, printed for the run log. It is not compared
/// with anything here; the scorer holds the golden.
fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for (at, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = at;
        }
    }
    best
}

fn path(name: &str) -> PathBuf {
    let value = env::var_os(name).unwrap_or_else(|| refuse(&format!("{name} must name a file")));
    let path = PathBuf::from(value);
    let meta =
        fs::metadata(&path).unwrap_or_else(|error| refuse(&format!("{}: {error}", path.display())));
    assert!(meta.is_file(), "{} is not a regular file", path.display());
    path
}

/// The second split's path, from the first one's: the pinned pack is two files whose names
/// differ in the split number only.
fn sibling(split1: &Path) -> PathBuf {
    let name = split1
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_else(|| refuse("the split-1 path has no UTF-8 file name"));
    let second = name.replace(SPLIT1_SUFFIX, SPLIT2_SUFFIX);
    assert_ne!(
        second,
        name,
        "{} is not part of a two-file pack",
        split1.display()
    );
    let path = split1.with_file_name(second);
    let meta =
        fs::metadata(&path).unwrap_or_else(|error| refuse(&format!("{}: {error}", path.display())));
    assert!(meta.is_file(), "{} is not a regular file", path.display());
    path
}

/// The frozen prompt's ids: comma separated, whitespace separated, or a mix of both.
fn tokens(path: PathBuf) -> Vec<u32> {
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| refuse(&format!("{}: {error}", path.display())));
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|token| !token.is_empty())
        .map(|token| {
            token.parse::<u32>().unwrap_or_else(|error| {
                refuse(&format!(
                    "{}: {token:?} is not a token id: {error}",
                    path.display()
                ))
            })
        })
        .collect()
}

fn cards() -> [[u8; 16]; 2] {
    let text = env::var("DAFLASH_QWEN4_TEST_UUIDS")
        .unwrap_or_else(|_| refuse("DAFLASH_QWEN4_TEST_UUIDS must list two card UUIDs in order"));
    let cards: Vec<[u8; 16]> = text.split(',').map(uuid).collect();
    assert_eq!(
        cards.len(),
        2,
        "this witness is written for the two-card plan"
    );
    assert_ne!(cards[0], cards[1], "the two card UUIDs are the same");
    [cards[0], cards[1]]
}

/// `nvidia-smi` UUID text (`GPU-` plus 32 hex digits) to native byte order. The prefix is
/// matched ASCII-insensitively; the digits must be exactly 32, so a mis-stripped prefix can
/// no longer pass as a 35-character "hex" body.
fn uuid(text: &str) -> [u8; 16] {
    let text = text.trim();
    let digits = match text.get(..4) {
        Some(prefix) if prefix.eq_ignore_ascii_case("GPU-") => &text[4..],
        _ => text,
    };
    let hex: Vec<u8> = digits.bytes().filter(|byte| *byte != b'-').collect();
    assert!(
        hex.len() == 32 && hex.iter().all(u8::is_ascii_hexdigit),
        "{text:?} is not a 16-byte GPU UUID"
    );
    std::array::from_fn(|i| {
        let pair = std::str::from_utf8(&hex[i * 2..i * 2 + 2]).expect("hex digits are ASCII");
        u8::from_str_radix(pair, 16).expect("checked hex digits")
    })
}

/// The exact `nvidia-smi --query-gpu=uuid --format=csv,noheader` line, including its newline,
/// is the shape the failed batch supplied.
#[test]
fn uuid_reads_nvidia_smi_text_and_rejects_the_rest() {
    const LINE: &str = "GPU-b896e375-9887-5298-b2a4-453657c456ae\n";
    let card = uuid(LINE);
    assert_eq!(card[0], 0xb8);
    assert_eq!(card[15], 0xae);
    // Only the prefix is case-insensitive.
    assert_eq!(uuid(&LINE.trim().to_ascii_lowercase())[..], card[..]);
    assert_eq!(uuid("B896E37598875298B2A4453657C456AE")[..], card[..]);
}

#[test]
#[should_panic(expected = "is not a 16-byte GPU UUID")]
fn uuid_refuses_a_body_that_is_not_32_digits() {
    uuid("GPU-b896e375-9887-5298-b2a4-453657c456ae0");
}

#[test]
#[should_panic(expected = "is not a 16-byte GPU UUID")]
fn uuid_refuses_non_hex_digits() {
    uuid("GPU-b896e375-9887-5298-b2a4-453657c456ag");
}

fn refuse(reason: &str) -> ! {
    eprintln!("qwen4 session witness refused: {reason}");
    std::process::exit(1)
}
