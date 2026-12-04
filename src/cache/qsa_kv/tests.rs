//! Focused checks for the host block store. It is bit-transparent, so the
//! fixtures compare raw bytes rather than numbers.
use super::*;

fn open(pool_tokens: u32, ram_budget: u64) -> Store {
    Store::new(Config {
        pool_tokens,
        ram_budget,
    })
    .unwrap()
}

fn key(slot: Slot, layer: u8, block: u32) -> Key {
    Key { slot, layer, block }
}

/// BF16 words a caller may legitimately store, including a NaN payload, an
/// infinity and negative zero, which a numeric conversion would not return
/// unchanged.
const WORDS: [u16; 4] = [0x7fc1, 0x8000, 0x0000, 0x7f80];

fn pattern(seed: usize, len: usize) -> Vec<u8> {
    (0..len / 2)
        .flat_map(|i| WORDS[(seed + i) % WORDS.len()].to_le_bytes())
        .collect()
}

#[test]
fn blocks_are_bitwise_across_slots_layers_and_short_tails() {
    // Five cells: ten tokens leave a two-token tail, so a/0/2 is 4,096 B.
    let mut store = open(1_024, 5 * BLOCK_BYTES as u64);
    let wide = store.admit(10).unwrap();
    let narrow = store.admit(2).unwrap();
    let written = [
        (key(wide, 0, 0), pattern(0, BLOCK_BYTES)),
        (key(wide, 0, 1), pattern(1, BLOCK_BYTES)),
        (key(wide, 0, 2), pattern(2, 4_096)),
        (key(wide, 5, 0), pattern(3, BLOCK_BYTES)),
        (key(narrow, 0, 0), pattern(4, 4_096)),
    ];
    for (at, bytes) in &written {
        store.write(*at, bytes).unwrap();
    }
    assert_eq!(store.stats().locked_bytes, 5 * BLOCK_BYTES as u64);

    // Every published block returns its own bytes, including the short tails.
    for (at, bytes) in &written {
        let mut dst = vec![0xa5; bytes.len()];
        store.read(*at, &mut dst).unwrap();
        assert_eq!(&dst, bytes);
    }

    // A selection is any set of published blocks, in any order: the result is
    // exactly those bytes and nothing else.
    let selection = [key(wide, 0, 2), key(wide, 5, 0), key(narrow, 0, 0)];
    let mut ordered = Vec::new();
    for at in selection {
        let bytes = &written.iter().find(|(k, _)| *k == at).unwrap().1;
        let mut dst = vec![0; bytes.len()];
        store.read(at, &mut dst).unwrap();
        ordered.extend(dst);
    }
    let expected: Vec<u8> = selection
        .iter()
        .flat_map(|at| written.iter().find(|(k, _)| *k == *at).unwrap().1.clone())
        .collect();
    assert_eq!(ordered, expected);
    assert_eq!(ordered.len(), BLOCK_BYTES + 2 * 4_096);

    // Rejections happen before a byte is copied: an unpublished in-range key,
    // a padded read of a short block, an out-of-range or malformed write, and
    // an update of a published block.
    let mut dst = vec![0x5au8; BLOCK_BYTES];
    assert_eq!(store.read(key(wide, 9, 1), &mut dst), Err(Error::Missing));
    assert_eq!(dst, vec![0x5au8; BLOCK_BYTES]);
    assert_eq!(
        store.read(key(wide, 0, 0), &mut dst[..4_096]),
        Err(Error::Length {
            expected: BLOCK_BYTES,
            got: 4_096,
        })
    );
    assert_eq!(
        store.read(key(wide, 0, 2), &mut dst),
        Err(Error::Length {
            expected: 4_096,
            got: BLOCK_BYTES,
        })
    );
    assert_eq!(
        store.write(key(wide, 0, 0), &pattern(9, BLOCK_BYTES)),
        Err(Error::Published)
    );
    assert_eq!(
        store.write(key(wide, LAYERS, 0), &[]),
        Err(Error::Layer(LAYERS))
    );
    assert_eq!(store.write(key(wide, 0, 3), &[]), Err(Error::Block(3)));

    // A handle belongs to the store that minted it.
    let mut other = open(64, 0);
    assert_eq!(
        other.write(key(wide, 0, 0), &pattern(0, BLOCK_BYTES)),
        Err(Error::UnadmittedSlot)
    );
}

#[test]
fn admission_reserves_pool_tokens_and_release_refunds() {
    let mut store = Store::new(Config::default()).unwrap();
    assert_eq!(store.stats().pool_tokens, DEFAULT_POOL_TOKENS);
    let first = store.admit(MAX_SLOT_TOKENS).unwrap();
    assert_eq!(store.stats().admitted_tokens, MAX_SLOT_TOKENS);
    // The default pool is one native context wide.
    assert_eq!(
        store.admit(1),
        Err(Error::Tokens {
            requested: 1,
            available: 0,
        })
    );
    store.release(first).unwrap();
    assert_eq!(store.stats().admitted_tokens, 0);
    let second = store.admit(1).unwrap();
    assert_ne!(first, second);
    // A released handle addresses nothing here and is never reissued.
    assert_eq!(
        store.write(key(first, 0, 0), &pattern(0, BYTES_PER_TOKEN_PER_LAYER)),
        Err(Error::UnadmittedSlot)
    );
    assert_eq!(store.release(first), Err(Error::UnadmittedSlot));

    // A slot is capped at one native context even with pool room.
    let mut wide = open(MAX_POOL_TOKENS, 0);
    assert_eq!(
        wide.admit(MAX_SLOT_TOKENS + 1),
        Err(Error::Tokens {
            requested: MAX_SLOT_TOKENS + 1,
            available: MAX_SLOT_TOKENS,
        })
    );
    assert_eq!(
        wide.admit(0),
        Err(Error::Tokens {
            requested: 0,
            available: MAX_SLOT_TOKENS,
        })
    );
    for _ in 0..4 {
        wide.admit(MAX_SLOT_TOKENS).unwrap();
    }
    assert_eq!(
        wide.admit(1),
        Err(Error::Tokens {
            requested: 1,
            available: 0,
        })
    );

    // The configured pool is checked, not clipped.
    assert_eq!(
        Store::new(Config {
            pool_tokens: 0,
            ram_budget: 0
        })
        .err(),
        Some(Error::PoolTokens(0))
    );
    assert_eq!(
        Store::new(Config {
            pool_tokens: MAX_POOL_TOKENS + 1,
            ram_budget: 0
        })
        .err(),
        Some(Error::PoolTokens(MAX_POOL_TOKENS + 1))
    );
}

#[test]
fn capacity_refusal_keeps_old_bytes_and_recycles_cells() {
    // A zero budget promises no capacity and publishes nothing.
    let mut store = open(4_096, 0);
    let slot = store.admit(1_536).unwrap();
    assert_eq!(
        store.write(key(slot, 0, 0), &pattern(1, BLOCK_BYTES)),
        Err(Error::Capacity {
            needed: BLOCK_BYTES as u64,
            available: 0,
        })
    );
    assert_eq!(
        store.read(key(slot, 0, 0), &mut [0u8; 1]).err(),
        Some(Error::Length {
            expected: BLOCK_BYTES,
            got: 1
        })
    );
    assert_eq!(store.stats().locked_bytes, 0);

    // Two cells are all the budget allows; the third block is refused instead
    // of overcommitting the ceiling.
    let budget = 2 * BLOCK_BYTES as u64;
    let mut store = open(4_096, budget);
    let slot = store.admit(1_536).unwrap();
    let mut sources = Vec::new();
    for block in 0..2 {
        let bytes = pattern(block as usize, BLOCK_BYTES);
        store.write(key(slot, 0, block), &bytes).unwrap();
        sources.push(bytes);
    }
    assert_eq!(store.stats().locked_bytes, budget);
    let refused = key(slot, 1, 0);
    assert_eq!(
        store.write(refused, &pattern(9, BLOCK_BYTES)),
        Err(Error::Capacity {
            needed: BLOCK_BYTES as u64,
            available: 0,
        })
    );
    assert_eq!(
        store.read(refused, &mut vec![0u8; BLOCK_BYTES]),
        Err(Error::Missing)
    );

    // Every block written before the refusal is still bitwise intact.
    let mut dst = vec![0u8; BLOCK_BYTES];
    for (block, bytes) in sources.iter().enumerate() {
        store.read(key(slot, 0, block as u32), &mut dst).unwrap();
        assert_eq!(
            &dst, bytes,
            "capacity failure must not disturb block {block}"
        );
    }

    // Release recycles the cells for the next slot without new slabs.
    store.release(slot).unwrap();
    let slot = store.admit(8).unwrap();
    store
        .write(key(slot, 9, 1), &pattern(5, BLOCK_BYTES))
        .unwrap();
    assert_eq!(store.stats().locked_bytes, budget);
}

/// One token's K then V planes of one layer, distinct per token and per plane,
/// so a packed selection that loses its order, a duplicate or the K/V split
/// cannot match the expected bytes.
fn token_planes(layer: u8, token: u32) -> Vec<u8> {
    (0..PLANE_BYTES / 2)
        .chain(0..PLANE_BYTES / 2)
        .enumerate()
        .flat_map(|(index, plane)| {
            let word = (token as u16).wrapping_mul(0x0101)
                ^ ((layer as u16) << 8)
                ^ ((plane as u16) << 12)
                ^ index as u16;
            word.to_le_bytes()
        })
        .collect()
}

#[test]
fn selected_planes_pack_in_caller_order_with_duplicates() {
    // Five cells: layer 0 publishes two of the three blocks, layer 3 all three.
    let mut store = open(1_024, 5 * BLOCK_BYTES as u64);
    let slot = store.admit(10).unwrap();
    for (layer, blocks) in [(0u8, 2u32), (3, 3)] {
        for block in 0..blocks {
            let tokens = (10 - block * TOKENS_PER_BLOCK).min(TOKENS_PER_BLOCK);
            let bytes: Vec<u8> = (block * TOKENS_PER_BLOCK..block * TOKENS_PER_BLOCK + tokens)
                .flat_map(|token| token_planes(layer, token))
                .collect();
            store.write(key(slot, layer, block), &bytes).unwrap();
        }
    }

    // A selection is an ordered sequence, not a set: one repeat and one
    // unaligned token, all inside the blocks both layers published.
    let ids = [7u32, 3, 3, 0, 1, 4, 6];
    let expected = |layer: u8| {
        let mut planes = vec![0u8; 2 * ids.len() * PLANE_BYTES];
        let (k, v) = planes.split_at_mut(ids.len() * PLANE_BYTES);
        for (index, &id) in ids.iter().enumerate() {
            let token = token_planes(layer, id);
            let at = index * PLANE_BYTES;
            k[at..at + PLANE_BYTES].copy_from_slice(&token[..PLANE_BYTES]);
            v[at..at + PLANE_BYTES].copy_from_slice(&token[PLANE_BYTES..]);
        }
        planes
    };
    let mut dst = vec![0xa5u8; 2 * ids.len() * PLANE_BYTES];
    for layer in [0u8, 3] {
        assert_eq!(
            store.pack_selected(slot, layer, &ids, &mut dst),
            Ok(ids.len() * PLANE_BYTES)
        );
        assert_eq!(dst, expected(layer), "layer {layer} planes");
    }

    // A refused selection copies nothing: an unpublished in-range block, a
    // token past the slot, an out-of-range layer, a wrong extent and a
    // selection past the indexer's budget.
    let mut dst = vec![0x5au8; 2 * ids.len() * PLANE_BYTES];
    for (layer, ids, error) in [
        (0u8, [6u32, 8].as_slice(), Error::Missing),
        (3, [9, 10].as_slice(), Error::Token(10)),
        (LAYERS, [0].as_slice(), Error::Layer(LAYERS)),
    ] {
        let mut short = vec![0x5au8; 2 * ids.len() * PLANE_BYTES];
        assert_eq!(
            store.pack_selected(slot, layer, ids, &mut short),
            Err(error)
        );
        assert_eq!(short, vec![0x5au8; short.len()]);
    }
    assert_eq!(
        store.pack_selected(slot, 0, &ids, &mut dst[..8]),
        Err(Error::Length {
            expected: 2 * ids.len() * PLANE_BYTES,
            got: 8,
        })
    );
    let wide = vec![0u32; MAX_SELECTED + 1];
    assert_eq!(
        store.pack_selected(slot, 0, &wide, &mut dst[..0]),
        Err(Error::Selected(MAX_SELECTED + 1))
    );
    assert_eq!(dst, vec![0x5au8; dst.len()]);

    // The packed planes are read-only: a released slot, and a handle from
    // another store, name no published block here.
    store.release(slot).unwrap();
    assert_eq!(
        store.pack_selected(slot, 0, &ids, &mut dst),
        Err(Error::UnadmittedSlot)
    );
    assert_eq!(
        open(64, 0).pack_selected(slot, 0, &ids, &mut dst),
        Err(Error::UnadmittedSlot)
    );
}
