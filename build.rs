//! Stamp capture provenance without making source archives require Git.
use std::{env, path::Path, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let result = Command::new("git").args(args).output().ok()?;
    result
        .status
        .success()
        .then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
}

fn main() {
    let head = git(&["rev-parse", "--git-path", "HEAD"]);
    if let Some(path) = &head {
        println!("cargo:rerun-if-changed={path}");
        if let Ok(value) = std::fs::read_to_string(path)
            && let Some(reference) = value.trim().strip_prefix("ref: ")
            && let Some(path) = git(&["rev-parse", "--git-path", reference])
            && Path::new(&path).exists()
        {
            println!("cargo:rerun-if-changed={path}");
        }
    } else {
        println!("cargo:rerun-if-changed=build.rs");
    }
    let commit = git(&["rev-parse", "HEAD"]).unwrap_or_default();
    println!("cargo:rustc-env=DAFLASH_SOURCE_COMMIT={commit}");
}
