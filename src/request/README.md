# Additive image request inputs

`image.rs` defines transport-independent PNG and text parts for one user turn with optional system text. A typed start or count call keeps the existing text request shape unchanged. The receiving engine owns image validation, profile checks and slot admission; these plain values run no code or I/O by themselves.
