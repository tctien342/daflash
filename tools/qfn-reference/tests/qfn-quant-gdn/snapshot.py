"""Make the graph-only scratch crate, keeping source provenance."""

import shutil

from fixtures import require

# Explicit scope: no serving, scheduler, CLI, eval or worktree-wide copy.
SOURCE = [
    "Cargo.toml", "Cargo.lock", "docs/model-assets.md",
    "src/lib.rs", "src/assets.rs", "src/kernels.rs", "src/loader.rs",
    "src/manifest.rs", "src/pack.rs", "src/request.rs",
    "src/slots/mod.rs", "src/slots/channel.rs", "src/slots/tests.rs",
    *("src/kernels/" + s for s in [
        "activation.rs", "ggml_tables.rs", "activation/tests.rs", "activation/tests/replay.rs",
    ]),
    *("src/loader/" + s + ".rs" for s in ["mapping", "parse", "splits", "tests"]),
    *("src/model/" + s + ".rs" for s in [
        "mod", "bpe", "chat", "config", "output", "tensors", "tokenizer",
    ]),
    *("src/cpu/" + s + ".rs" for s in [
        "mod", "attention", "budget", "f32_diff", "gdn", "hc", "moe", "packed", "ple", "qsa",
    ]),
]

HOOK = """        #[cfg(test)]
        if super::quant_gdn_diff::use_prepared(&self.view.info().name, self.view.info().dtype) {
            let prepared = kernels::prepare_projection_input(self.view.info().dtype, input)
                .map_err(|e| self.error(e.to_string()))?;
            for (r, out) in result.iter_mut().enumerate() {
                *out = prepared.dot_row(self.bytes_at(r, plane)?)
                    .map_err(|e| self.error(e.to_string()))?;
            }
            return Ok(result);
        }
"""


def replace_once(text, old, new):
    require(text.count(old) == 1, f"scratch patch anchor changed: {old!r}")
    return text.replace(old, new, 1)


def patch(path, transform):
    path.write_text(transform(path.read_text()))


def build_tree(root, out, binder):
    original, candidate = out / "original-source", out / "rust-source"
    for name in SOURCE:
        dest = original / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, dest)
    shutil.copytree(original, candidate)
    # Trim only modules outside the graph's dependency scope and tests that
    # require those scopes. Leave the model's schema assertions and graph code intact.
    def lib(text):
        for mod in ("profiles", "wire", "scheduler", "serving"):
            text = replace_once(text, f"pub mod {mod};\n", "")
        return text

    def cpu(text):
        for decl in ("mod charged_drain_tests;", "pub(crate) mod charged_session_tests;",
                     "mod owned_tests;", "mod quant_head_diff;", "pub(crate) mod tests;"):
            text = replace_once(text, f"#[cfg(test)]\n{decl}\n", "")
        return text + "\n#[cfg(test)]\nmod quant_gdn_diff;\n"

    def budget(text):
        marker = "\n#[cfg(test)]\nmod tests {\n"
        require(text.count(marker) == 1, "budget test anchor changed")
        return text.split(marker, 1)[0] + "\n"

    def packed(text):
        old = "        let mut result = zeros(self.rows)?;\n"
        return replace_once(text, old, old + HOOK)

    patch(candidate / "src/lib.rs", lib)
    patch(candidate / "src/model/mod.rs",
          lambda text: replace_once(text, "#[cfg(test)]\nmod tests;\n", ""))
    patch(candidate / "src/cpu/mod.rs", cpu)
    patch(candidate / "src/cpu/budget.rs", budget)
    patch(candidate / "src/cpu/packed.rs", packed)
    shutil.copyfile(binder, candidate / "src/cpu/quant_gdn_diff.rs")
    return candidate
