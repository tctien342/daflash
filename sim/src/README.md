# Executable fixture

`main.rs` owns the logical clock and state for one simulation. The `run(mode)` entry point takes a topology name and prints a trace to stdout. The CLI returns 2 for an invalid mode or argument count. `Pool` checks the epoch before committing. `Transfers` owns in-flight and resident entries keyed by device and expert, for one model and layout. `place` selects the device with the earliest predicted finish given compute and data availability.

The fixture uses the Rust standard library. It has no threads, network I/O or persistent state. Extend it when a race can be expressed as a deterministic sequence of events. Use the [tool tests](../../tools/README.md) to exercise real process and lock concurrency. See the [simulator guide](../README.md) for commands and the limits of the evidence.
