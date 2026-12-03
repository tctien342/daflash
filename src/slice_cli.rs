//! Eval-only command-line options for layer capture and replay.
use std::{ffi::OsString, ops::Range, path::PathBuf};

use crate::{USAGE, WeightMode, cpu_selection, cpu_threads, eval::Rows, next_text};
use daflash::{
    assets,
    cpu::slices::{SliceSource, replay},
};

type EvalOutputs = (Rows, Option<PathBuf>, Option<PathBuf>);

pub(super) fn eval_outputs(
    args: &mut impl Iterator<Item = OsString>,
) -> Result<EvalOutputs, String> {
    let (mut rows, mut logits, mut capture) = (Rows::Final, None, None);
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--logits" | "--all-logits") if logits.is_none() => {
                rows = if flag == "--all-logits" {
                    Rows::All
                } else {
                    Rows::Final
                };
                logits = Some(PathBuf::from(args.next().ok_or(USAGE)?));
            }
            Some("--capture-slices") if capture.is_none() => {
                capture = Some(PathBuf::from(args.next().ok_or(USAGE)?));
            }
            _ => return Err(USAGE.into()),
        }
    }
    Ok((rows, logits, capture))
}

fn pos_range(text: &str) -> Result<Range<usize>, String> {
    let (a, b) = text.split_once("..").ok_or("positions must be a..b")?;
    let range = a.parse().map_err(|_| "invalid first position")?
        ..b.parse().map_err(|_| "invalid end position")?;
    if Range::<usize>::is_empty(&range) {
        return Err("positions must be a nonempty, zero-based half-open range".into());
    }
    Ok(range)
}

pub(super) fn run(mut args: impl Iterator<Item = OsString>) -> Result<(), String> {
    let archive = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut layers = None;
    let mut positions = None;
    let mut repeat = None;
    let mut threads = None;
    let mut trusted = false;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--layers") if layers.is_none() => {
                layers = Some(next_text(&mut args).ok_or(USAGE)?)
            }
            Some("--positions") if positions.is_none() => {
                positions = Some(pos_range(&next_text(&mut args).ok_or(USAGE)?)?)
            }
            Some("--repeat") if repeat.is_none() => {
                let n = next_text(&mut args)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|n| (1..=1000).contains(n))
                    .ok_or("--repeat must be 1..=1000")?;
                repeat = Some(n);
            }
            Some("--cpu-threads") if threads.is_none() => {
                threads = Some(cpu_threads(next_text(&mut args))?)
            }
            Some("--trust-weights") if !trusted => trusted = true,
            _ => return Err(USAGE.into()),
        }
    }
    let layers = layers.ok_or("slice requires --layers")?;
    let source = SliceSource::open(&archive)?;
    let execution = cpu_selection(Some(threads.unwrap_or_else(|| source.threads())), None)?
        .build()?
        .map(|set| set.execution());
    let mode = if trusted {
        WeightMode::TrustedMmap
    } else {
        WeightMode::Mmap
    };
    let pack = mode.open(source.pack_dir(), assets::weight_bytes())?;
    replay(
        source,
        &pack,
        execution.as_ref(),
        &layers,
        positions,
        repeat.unwrap_or(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_keeps_logit_and_capture_paths_distinct() {
        let mut args = ["--capture-slices", "a", "--all-logits", "b"]
            .into_iter()
            .map(OsString::from);
        let (rows, logits, capture) = eval_outputs(&mut args).unwrap();
        assert!(rows == Rows::All);
        assert_eq!(logits, Some("b".into()));
        assert_eq!(capture, Some("a".into()));
        let mut args = ["--capture-slices", "a", "--capture-slices", "b"]
            .into_iter()
            .map(OsString::from);
        assert!(eval_outputs(&mut args).is_err());
    }

    #[test]
    fn positions_are_half_open_and_nonempty() {
        assert_eq!(pos_range("3..8").unwrap(), 3..8);
        for malformed in ["3", "3..3", "8..3", "-1..3", "0..1..2", ".."] {
            assert!(pos_range(malformed).is_err(), "{malformed}");
        }
    }
}
