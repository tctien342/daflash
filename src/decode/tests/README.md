# Target row adapter

[`cpu.rs`](cpu.rs) binds the existing reduced QFN CPU fixture twice, with QSA in one layer, and takes actual logit rows from successive target steps. One branch is the ordinary first-max reference; the other supplies the candidate bonus row. It checks the selected prefix and bonus, correction at a deliberate mismatch, and an unchanged private CPU frontier after malformed verifier input. The fixture needs no original assets, network, slot, checkpoint, or publication path.

Run `cargo test --offline --locked --lib decode::tests::cpu::`.
