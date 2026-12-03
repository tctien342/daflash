# QFN image token rendering

`render_image_chat` extends the pinned single-user template with ordered image spans. It accepts text and resolved nonzero image cell counts, rejects caller-spelled controls and records image pad ranges for embedding injection. A vision start/end pair remains ordinary control tokens. It does not decode media. `cargo test --offline --locked --lib model::chat` checks joins, trimming, controls and cell counts.
