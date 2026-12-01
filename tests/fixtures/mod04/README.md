# MOD-04 reduced fixture

Generate the deterministic synthetic inputs, then run the isolated library tests:

```sh
python3 -B tests/fixtures/mod04/produce-v1.py
export DAFLASH_MOD04_FIXTURE_DIR="$PWD/tests/fixtures/mod04"
export DAFLASH_MOD04_P7_EXPECTATIONS="$PWD/tests/fixtures/mod04/expectations.json"
cargo test --offline --locked --lib serving::mod04_readiness::tests::
```

The MoE binding is test-only. This branch is not a production model registration.
