# BPE text-chat fixture

`text_chat_tokenizer` constructs an immutable synthetic vocabulary and merge table for library tests that call the actual text-chat renderer. It uses GPT-2 byte fallbacks, two BPE merges, and the renderer's control IDs. This is not a model asset and it substitutes the pinned-template match flag; it does not test metadata digest acceptance. No file I/O or inference is involved. Run `cargo test --offline --locked --lib wire::provider_count` for the integration case that uses this fixture.
