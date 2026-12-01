# MOD-04 reduced fixture

The test-only MoE fixtures run in `cargo test --offline --locked` without environment variables or a generator. The tests open the two checked-in synthetic GGUFs through the normal authenticated revision loader and hash the raw independent oracle before parsing it. Missing or changed inputs fail the test.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `moe-v1-a.gguf` | 2672 | `cbd19c101de8bf6ce53bb8bc57a359395bfebe89a39723ca79a4bec72adce78e` |
| `moe-v1-b.gguf` | 2672 | `c257307ba39a743e752fce64a6af44d7f7cb6c9fc5918b5d2c47fbedea18591a` |
| `expectations.json` | 6452 | `578bcf72e22d749334b5f3314b26cdcf00cb6a6aa08ca7b176cfbe4fcfbfb31e` |

A and B are the deterministic v1 outputs of `produce-v1.py` using `operands-v1.json` and `fixture-spec-v1.md`. To reproduce them for an audit, copy those three source files to a scratch directory and run `python3 -B produce-v1.py` there. The generator also writes rejection fixtures in scratch; none are tracked or used by the default tests.

`expectations.json` is the unchanged, independently produced Cut B final-feedback oracle for both revisions. The fixture producer does not generate it. The raw digests are pinned, so the three payloads are excluded from Git line-ending conversion. Only the two named synthetic GGUFs are exceptions to the repository's GGUF ignore rule.

This is not a production model registration or original-model data.
