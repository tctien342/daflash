# Simulating scheduling on a Mac

`daflash-sim` is a Rust binary that uses the standard library, a logical clock and fixed topologies. Fixtures execute on macOS and Linux CPUs without GPU drivers, GGUF weights or a FLOPS model. Each scenario produces a deterministic trace. Use it to examine ownership, token commitment and transfer cost assumptions before reserving a GPU window.

```sh
cargo run --offline --locked --manifest-path sim/Cargo.toml -- mixed
cargo run --offline --locked --manifest-path sim/Cargo.toml -- cpu
cargo test --offline --locked --manifest-path sim/Cargo.toml
```

| Scenario | Simulated devices |
|---|---|
| `cpu` | CPU only |
| `vulkan` | CPU and one Vulkan GPU |
| `mixed` | CPU, one CUDA GPU and one Vulkan GPU |
| `four` | CPU and four GPUs across both backends |

One pool admits four slots. All four request expert 7 on the same device, so the fixture schedules one logical 4096-byte payload. One slot cancels and a new request takes its slot index. When the transfer completes, only the three rows whose original epochs are valid can commit. The fixture then injects a queue delay on the selected device and routes the next work item according to predicted completion time. Reported costs and bytes come from the fixture. In the CPU scenario, bytes represent materialization within the memory domain.

The [source and tests](src/README.md) use Cargo with no external packages. Cargo builds into `sim/target` by default. Set a separate `CARGO_TARGET_DIR` for each agent if needed. Consult the [slots](../modules/slots/README.md), [scheduler](../modules/scheduler/README.md), [transport](../modules/transport/README.md) and [cache](../modules/cache/README.md) contracts for the corresponding semantics. Test coverage here is limited to the cases above. Record actual hardware performance under the [benchmark protocol](../docs/benchmark.md).
