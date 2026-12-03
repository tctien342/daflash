"""Map synthetic path lists to test-ladder rungs; no git, no cargo."""

import unittest

import test_affected as planner

MODULES = planner.lib_modules(planner.CRATE_ROOT)


def plan_for(paths):
    return planner.classify(paths, MODULES)


def rendered(paths):
    return "\n".join(planner.render(plan_for(paths), "BASE"))


class ModulePaths(unittest.TestCase):
    def test_lib_declarations(self):
        self.assertEqual({"cpu", "wire", "cache", "gpu_experts"},
                         planner.lib_modules_text(
                             "pub mod cpu;\nmod wire;\n#[cfg(test)]\npub(crate) mod cache {\n"
                             "    mod inner;\n}\n#[path = \"backends/cuda/mod.rs\"]\n"
                             "pub mod gpu_experts;\n"))

    def test_nested_module(self):
        self.assertEqual("cpu::moe", planner.rust_module("src/cpu/moe.rs", MODULES))
        self.assertEqual("assets", planner.rust_module("src/assets.rs", MODULES))
        self.assertEqual("wire", planner.rust_module("src/wire/mod.rs", MODULES))

    def test_deeper_paths_select_their_directory(self):
        self.assertEqual("wire", planner.rust_module("src/wire/sub/http.rs", MODULES))
        self.assertEqual("cpu", planner.rust_module("src/cpu/gdn/simd.rs", MODULES))
        self.assertEqual("cpu", planner.rust_module("src/cpu/moe/experts.rs", MODULES))

    def test_unreachable_from_lib(self):
        self.assertIsNone(planner.rust_module("src/main.rs", MODULES))
        self.assertIsNone(planner.rust_module("tests/integration.rs", MODULES))
        self.assertIsNone(planner.rust_module("docs/README.md", MODULES))

    def test_collapses_to_smallest_prefixes(self):
        self.assertEqual(["cpu"], planner.collapse(["cpu::moe", "cpu", "cpu::moe::experts"]))
        self.assertEqual(["cpu::moe", "wire"], planner.collapse(["cpu::moe", "wire::http", "wire"]))
        self.assertEqual(["cpu::mod04_moe", "cpu::moe"],
                         planner.collapse(["cpu::moe", "cpu::mod04_moe", "cpu::moe"]))


class Rungs(unittest.TestCase):
    def test_docs_only(self):
        self.assertEqual(["no tests"],
                         rendered(["docs/design.md", "README.md", "modules/README.md"]).splitlines()[1:])

    def test_source_readmes_are_docs(self):
        plan = plan_for(["src/scheduler/README.md", "src/scheduler/ragged.rs"])
        self.assertEqual(["scheduler::ragged"], plan["cargo_filters"])
        self.assertEqual(["no tests"], rendered(["src/wire/README.md"]).splitlines()[1:])

    def test_full_suite_paths(self):
        for path in ("src/lib.rs", "Cargo.toml", "Cargo.lock", "build.rs", "src/main.rs"):
            plan = plan_for([path])
            self.assertTrue(plan["full_suite"], path)
            self.assertEqual(("cargo", "test", "--offline", "--locked"), planner.commands(plan)[0][0])

    def test_lib_module_filter(self):
        plan = plan_for(["src/cpu/moe.rs", "src/wire/http.rs"])
        self.assertEqual(["cpu::moe", "wire::http"], plan["cargo_filters"])
        self.assertEqual(("cargo", "test", "--offline", "--locked", "--lib", "cpu::moe"),
                         planner.commands(plan)[0][0])

    def test_nested_module_collapses_into_parent(self):
        self.assertEqual(["cpu"], plan_for(["src/cpu/mod.rs", "src/cpu/moe/experts.rs"])["cargo_filters"])

    def test_kernel_change_needs_t1(self):
        for path in ("src/kernels/activation.rs", "src/kernels.rs", "src/cpu/gdn/simd.rs"):
            self.assertTrue(plan_for([path])["t1"], path)
        self.assertFalse(plan_for(["src/cpu/moe.rs"])["t1"])

    def test_layer_kinds(self):
        self.assertEqual(["gdn"], plan_for(["src/cpu/gdn_checkpoint.rs"])["t2"])
        self.assertEqual(["hc", "moe"], plan_for(["src/cpu/moe.rs", "src/cpu/hc.rs"])["t2"])
        self.assertEqual(["head"], plan_for(["src/cpu/head.rs"])["t2"])
        self.assertEqual(["ple"], plan_for(["src/cpu/ple_source.rs"])["t2"])
        self.assertEqual(sorted(planner.LAYER_KINDS),
                         plan_for(["src/cpu/mod.rs", "src/cpu/gdn/simd.rs"])["t2"])

    def test_test_modules_need_no_slice(self):
        for path in ("src/cpu/tests.rs", "src/cpu/moe/q5_routed_tests.rs"):
            self.assertEqual([], plan_for([path])["t2"], path)

    def test_python_targets(self):
        self.assertEqual(["test_bench.py"], plan_for(["tools/test_bench.py"])["python_tests"])
        self.assertEqual(("python3", "-B", "tools/test_bench.py"),
                         planner.commands(plan_for(["tools/test_bench.py"]))[0][0])
        self.assertTrue(plan_for(["tools/bench.py"])["python_all"])
        self.assertTrue(plan_for(["tools/README.md"])["python_all"])

    def test_simulator(self):
        self.assertEqual(("cargo", "test", "--offline", "--locked", "--manifest-path", "sim/Cargo.toml"),
                         planner.commands(plan_for(["sim/src/lib.rs"]))[0][0])

    def test_unmapped_paths_add_no_rung(self):
        self.assertEqual("no tests", rendered(["web/panel.js"]).splitlines()[1])

    def test_plan_names_upper_rungs_without_running_them(self):
        text = rendered(["src/kernels/simd/avx2.rs", "src/cpu/qsa.rs"])
        self.assertEqual("T0 cargo: cpu::qsa, kernels", text.splitlines()[1])
        self.assertIn("T1: operator replay (kernel, SIMD or dtype)", text)
        self.assertIn("T2: qsa", text)
        self.assertIn("T3:", text)
        self.assertIn("T4:", text)


class Checkout(unittest.TestCase):
    def test_lib_modules_cover_the_cli_free_sources(self):
        self.assertIn("cpu", MODULES)
        self.assertNotIn("main", MODULES)


if __name__ == "__main__":
    unittest.main()
