//! MOD-01/05: raw byte-level BPE with the qwen35 pre-tokenizer.
//!
//! Qwen4's whole-piece lookup is adapted from llama.cpp `src/llama-vocab.cpp`
//! at 74e7f44650e264c311e777cd894e24f9847dc050 (#33626); see `bpe/LICENSE.ggml`.
//!
//! `encode` handles ordinary text only. It never recognizes a control or
//! user-defined spelling and never inserts BOS or EOS; the renderer inserts
//! validated special IDs and checks caller text with
//! [`QfnTokenizer::contains_reserved_spelling`] first.
//!
//! `decode_bytes` mirrors llama.cpp's `special=true` path: UNUSED tokens decode
//! to no bytes and CONTROL/USER_DEFINED tokens to their literal payload. It
//! returns bytes rather than text because one UTF-8 sequence can span tokens.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

use regex::Regex;

use crate::manifest::{Metadata, Value};

#[cfg(test)]
pub(super) mod test_fixture;

use super::tokenizer::{NORMAL, UNUSED, checked_tables, is_reserved_role, matches_qwen4_template};

#[derive(Clone, Copy)]
struct Merge {
    rank: u32,
    result: u32,
}

const MISSING_BYTE: u32 = u32::MAX;
const NO_INDEX: usize = usize::MAX;

/// The pinned vocabulary, merge ranks and qwen35 pre-tokenizer.
pub struct QfnTokenizer {
    tokens: Vec<String>,
    /// GGUF `tokenizer.ggml.token_type` per ID.
    roles: Vec<u8>,
    merges: HashMap<(u32, u32), Merge>,
    byte_ids: [u32; 256],
    byte_decoder: HashMap<char, u8>,
    whole_tokens: Option<HashMap<String, u32>>,
    reserved: Vec<String>,
    pretok: Regex,
    whitespace: Regex,
    pinned_chat_template: bool,
}

impl QfnTokenizer {
    /// Build from checked tokenizer metadata. A different chat template leaves
    /// [`Self::matches_pinned_chat_template`] false; it does not fail the raw
    /// tokenizer, whose tables are independent of the template text.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, String> {
        let tables = checked_tables(metadata)?;

        let mut tokens = Vec::with_capacity(tables.tokens.len());
        for (id, value) in tables.tokens.iter().enumerate() {
            let Value::Text(text) = value else {
                return Err(format!("tokenizer metadata token {id}: expected string"));
            };
            tokens.push(text.clone());
        }

        let mut roles = Vec::with_capacity(tables.types.len());
        for (id, value) in tables.types.iter().enumerate() {
            let Value::Int(role) = value else {
                return Err(format!("tokenizer metadata token_type {id}: expected int"));
            };
            roles.push(u8::try_from(*role).map_err(|_| {
                format!("tokenizer metadata token_type {id}: role {role} outside 0..=255")
            })?);
        }

        let mut merges = Vec::with_capacity(tables.merges.len());
        for (rank, value) in tables.merges.iter().enumerate() {
            let Value::Text(pair) = value else {
                return Err(format!("tokenizer metadata merge {rank}: expected string"));
            };
            merges.push(pair.clone());
        }

        let pinned_chat_template = if tables.qwen4 {
            matches_qwen4_template(metadata)
        } else {
            super::chat::matches_template(metadata)
        };
        from_parts(tokens, roles, merges, tables.qwen4, pinned_chat_template)
    }

    /// Match the three-ID CPU fixture with ordinary, distinct one-byte tokens.
    /// Keep the remaining byte fallbacks so encode/decode use the real BPE code.
    #[cfg(test)]
    pub(crate) fn for_reduced_cpu(ascii: [u8; 3]) -> Self {
        assert!(ascii.iter().all(u8::is_ascii_graphic));
        let alphabet = byte_alphabet();
        let mut tokens = Vec::with_capacity(alphabet.len());
        tokens.extend(ascii.map(|byte| char::from(byte).to_string()));
        tokens.extend(
            alphabet
                .into_iter()
                .filter(|ch| !ascii.iter().any(|&byte| char::from(byte) == *ch))
                .map(String::from),
        );
        from_parts(
            tokens,
            vec![NORMAL as u8; alphabet.len()],
            vec![],
            false,
            false,
        )
        .unwrap()
    }

    /// Tokenize ordinary UTF-8 text. No BOS/EOS insertion and no special-token
    /// recognition: reserved spellings are encoded as their ordinary pieces.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let rest = &text[pos..];
            if let Some(found) = self.pretok.find(rest) {
                if found.start() != 0 {
                    return Err("qwen35 pre-tokenizer did not anchor at the current piece".into());
                }
                let end = pos + found.end();
                self.encode_piece(&text[pos..end], &mut ids)?;
                pos = end;
                continue;
            }

            let Some(run) = self.whitespace.find(rest) else {
                // No qwen35 alternative matched, so emit one code point.
                let ch = rest
                    .chars()
                    .next()
                    .ok_or("qwen35 pre-tokenizer stalled at end of text")?;
                let end = pos + ch.len_utf8();
                self.encode_piece(&text[pos..end], &mut ids)?;
                pos = end;
                continue;
            };
            if run.start() != 0 {
                return Err("qwen35 whitespace split did not anchor at the current piece".into());
            }

            let run_end = pos + run.end();
            let run_text = &text[pos..run_end];
            let mut count = 0usize;
            let mut last_crlf_end = None;
            for (offset, ch) in run_text.char_indices() {
                if ch == '\r' || ch == '\n' {
                    last_crlf_end = Some(pos + offset + ch.len_utf8());
                }
                count += 1;
            }
            let end = if let Some(last_crlf_end) = last_crlf_end {
                // \s*[\r\n]+: split after the last carriage return or newline.
                last_crlf_end
            } else if count > 1 && run_end < text.len() {
                // \s+(?!\S): leave the final whitespace code point for the next piece.
                let last = run_text
                    .chars()
                    .next_back()
                    .ok_or("qwen35 whitespace split produced an empty run")?;
                run_end - last.len_utf8()
            } else {
                // \s+
                run_end
            };
            self.encode_piece(&text[pos..end], &mut ids)?;
            pos = end;
        }
        Ok(ids)
    }

    /// Bytes under llama.cpp's `special=true` policy. Reserved IDs decode to
    /// their spelling and UNUSED IDs give no bytes. An ID outside the vocabulary,
    /// an unsupported role, or an invalid byte-alphabet symbol is an error.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(&role) = self.roles.get(id as usize) else {
                return Err(format!("token ID {id} is outside the QFN vocabulary"));
            };
            let role = i64::from(role);
            let spelling = &self.tokens[id as usize];
            if role == UNUSED {
                continue;
            }
            if is_reserved_role(role) {
                bytes.extend_from_slice(spelling.as_bytes());
                continue;
            }
            if role != NORMAL {
                return Err(format!(
                    "token ID {id} has unsupported tokenizer role {role}"
                ));
            }
            for ch in spelling.chars() {
                let Some(&byte) = self.byte_decoder.get(&ch) else {
                    return Err(format!(
                        "token ID {id} contains {ch:?}, outside the qwen35 byte alphabet"
                    ));
                };
                bytes.push(byte);
            }
        }
        Ok(bytes)
    }

    /// Whether `text` contains a spelling the pinned reference parses as a
    /// special literal: UNKNOWN, CONTROL and USER_DEFINED token types.
    pub(super) fn contains_reserved_spelling(&self, text: &str) -> bool {
        self.reserved
            .iter()
            .any(|spelling| text.contains(spelling.as_str()))
    }

    /// True only for a validated NORMAL token. UNUSED, reserved and out-of-range
    /// IDs are false.
    pub(super) fn is_plain_token(&self, id: u32) -> bool {
        self.roles
            .get(id as usize)
            .is_some_and(|&role| i64::from(role) == NORMAL)
    }

    pub(super) fn matches_pinned_chat_template(&self) -> bool {
        self.whole_tokens.is_none() && self.pinned_chat_template
    }

    pub(super) fn matches_qwen4_chat_template(&self) -> bool {
        self.whole_tokens.is_some() && self.pinned_chat_template
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), String> {
        if let Some(whole_tokens) = &self.whole_tokens {
            // The GGUF vocabulary spells pre-token bytes in the GPT-2 alphabet.
            let mut word = String::with_capacity(piece.len());
            for byte in piece.bytes() {
                word.push_str(&self.tokens[self.byte_ids[byte as usize] as usize]);
            }
            if let Some(&id) = whole_tokens.get(&word) {
                out.push(id);
                return Ok(());
            }
        }

        let mut symbols = Vec::with_capacity(piece.len());
        for byte in piece.bytes() {
            let id = self.byte_ids[byte as usize];
            if id == MISSING_BYTE {
                return Err(format!(
                    "qwen35 vocabulary has no single-byte token for 0x{byte:02x}"
                ));
            }
            symbols.push(id);
        }
        let count = symbols.len();
        if count == 0 {
            return Ok(());
        }

        let mut prev: Vec<usize> = (0..count)
            .map(|index| index.checked_sub(1).unwrap_or(NO_INDEX))
            .collect();
        let mut next: Vec<usize> = (0..count)
            .map(|index| {
                if index + 1 == count {
                    NO_INDEX
                } else {
                    index + 1
                }
            })
            .collect();
        let mut alive = vec![true; count];
        let mut heap = BinaryHeap::new();
        for left in 0..count {
            push_pair(&self.merges, &mut heap, &symbols, &next, left);
        }

        let mut remaining = count;
        while remaining > 1 {
            let Some(Reverse((rank, left, right))) = heap.pop() else {
                break;
            };
            if !alive[left] || !alive[right] || next[left] != right {
                continue;
            }
            let Some(merge) = self.merges.get(&(symbols[left], symbols[right])) else {
                continue;
            };
            if merge.rank != rank {
                continue;
            }
            symbols[left] = merge.result;
            alive[right] = false;
            next[left] = next[right];
            if next[left] != NO_INDEX {
                prev[next[left]] = left;
            }
            remaining -= 1;
            push_pair(&self.merges, &mut heap, &symbols, &next, left);
            if prev[left] != NO_INDEX {
                push_pair(&self.merges, &mut heap, &symbols, &next, prev[left]);
            }
        }

        for (index, &id) in symbols.iter().enumerate() {
            if !alive[index] {
                continue;
            }
            if !self.is_plain_token(id) {
                return Err(format!(
                    "qwen35 BPE produced non-NORMAL token {id} for ordinary text"
                ));
            }
            out.push(id);
        }
        Ok(())
    }
}

fn push_pair(
    merges: &HashMap<(u32, u32), Merge>,
    heap: &mut BinaryHeap<Reverse<(u32, usize, usize)>>,
    symbols: &[u32],
    next: &[usize],
    left: usize,
) {
    let right = next[left];
    if right == NO_INDEX {
        return;
    }
    if let Some(merge) = merges.get(&(symbols[left], symbols[right])) {
        heap.push(Reverse((merge.rank, left, right)));
    }
}

fn from_parts(
    tokens: Vec<String>,
    roles: Vec<u8>,
    merge_text: Vec<String>,
    qwen4: bool,
    pinned_chat_template: bool,
) -> Result<QfnTokenizer, String> {
    if tokens.len() != roles.len() {
        return Err(format!(
            "QFN tokenizer has {} spellings but {} roles",
            tokens.len(),
            roles.len()
        ));
    }

    let mut normal: HashMap<&str, u32> = HashMap::with_capacity(tokens.len());
    for (id, text) in tokens.iter().enumerate() {
        if i64::from(roles[id]) == NORMAL {
            let id = u32::try_from(id).map_err(|_| "QFN vocabulary exceeds u32 IDs")?;
            if normal.insert(text.as_str(), id).is_some() {
                return Err(format!(
                    "QFN tokenizer has duplicate NORMAL spelling {text:?}"
                ));
            }
        }
    }

    let mut merges: HashMap<(u32, u32), Merge> = HashMap::with_capacity(merge_text.len());
    for (rank, pair) in merge_text.iter().enumerate() {
        let Some((left, right)) = pair.split_once(' ') else {
            return Err(format!(
                "QFN merge {rank} {pair:?}: expected \"left right\""
            ));
        };
        if left.is_empty() || right.is_empty() || left.contains(' ') || right.contains(' ') {
            return Err(format!("QFN merge {rank} {pair:?}: malformed pair"));
        }
        let Some(&left_id) = normal.get(left) else {
            return Err(format!(
                "QFN merge {rank} {pair:?}: left {left:?} is not a NORMAL token"
            ));
        };
        let Some(&right_id) = normal.get(right) else {
            return Err(format!(
                "QFN merge {rank} {pair:?}: right {right:?} is not a NORMAL token"
            ));
        };
        let mut joined = String::with_capacity(left.len() + right.len());
        joined.push_str(left);
        joined.push_str(right);
        let Some(&result) = normal.get(joined.as_str()) else {
            return Err(format!(
                "QFN merge {rank} {pair:?}: result {joined:?} is not a NORMAL token"
            ));
        };
        let rank = u32::try_from(rank).map_err(|_| "QFN merge rank exceeds u32")?;
        if merges
            .insert((left_id, right_id), Merge { rank, result })
            .is_some()
        {
            return Err(format!("QFN merge {rank} repeats pair {left:?} {right:?}"));
        }
    }

    let alphabet = byte_alphabet();
    let mut byte_ids = [MISSING_BYTE; 256];
    let mut byte_decoder = HashMap::with_capacity(256);
    for (byte, &ch) in alphabet.iter().enumerate() {
        byte_decoder.insert(ch, byte as u8);
        let mut spelling = String::new();
        spelling.push(ch);
        let Some(&id) = normal.get(spelling.as_str()) else {
            return Err(format!(
                "QFN vocabulary has no single-byte token for 0x{byte:02x}"
            ));
        };
        byte_ids[byte] = id;
    }

    let mut reserved: Vec<String> = Vec::new();
    for (id, &role) in roles.iter().enumerate() {
        if is_reserved_role(i64::from(role)) {
            reserved.push(tokens[id].clone());
        }
    }
    reserved.sort();
    reserved.dedup();

    let pretok = Regex::new(
        r"\A(?:(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*)",
    )
    .map_err(|error| format!("qwen35 pre-tokenizer regex: {error}"))?;
    let whitespace =
        Regex::new(r"\A\s+").map_err(|error| format!("qwen35 whitespace regex: {error}"))?;

    let whole_tokens = qwen4.then(|| {
        normal
            .iter()
            .map(|(&text, &id)| (text.to_owned(), id))
            .collect()
    });
    Ok(QfnTokenizer {
        tokens,
        roles,
        merges,
        byte_ids,
        byte_decoder,
        whole_tokens,
        reserved,
        pretok,
        whitespace,
        pinned_chat_template,
    })
}

/// GPT-2 bytes-to-unicode alphabet used by qwen35 token spellings.
fn byte_alphabet() -> [char; 256] {
    let mut alphabet = ['\0'; 256];
    let mut next = 0u32;
    for byte in 0..=u8::MAX {
        let printable = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        alphabet[byte as usize] = if printable {
            char::from(byte)
        } else {
            let ch = char::from_u32(256 + next)
                .expect("the GPT-2 byte alphabet stays within Unicode scalar values");
            next += 1;
            ch
        };
    }
    alphabet
}

#[cfg(test)]
mod tests {
    use super::super::tokenizer::{CONTROL, USER_DEFINED};
    use super::*;

    fn fixture() -> QfnTokenizer {
        let mut tokens: Vec<_> = byte_alphabet().map(String::from).into();
        let mut roles = vec![NORMAL as u8; tokens.len()];
        for (spelling, role) in [
            ("bc", NORMAL),
            ("ab", NORMAL),
            ("abc", NORMAL),
            ("aa", NORMAL),
            ("aaaa", NORMAL),
            ("Ġa", NORMAL),
            ("<|im_end|>", CONTROL),
            ("<think>", USER_DEFINED),
            ("[PAD]", UNUSED),
        ] {
            tokens.push(spelling.into());
            roles.push(role as u8);
        }
        let merges = ["b c", "a b", "a bc", "a a", "aa aa", "Ġ a"].map(String::from);
        from_parts(tokens, roles, merges.into(), false, false).unwrap()
    }

    #[test]
    fn merge_rank_and_leftmost_ties_are_stable() {
        let tokenizer = fixture();
        assert_eq!(tokenizer.encode("abc").unwrap(), [258]);
        assert_eq!(tokenizer.encode("aaa").unwrap(), [259, u32::from(b'a')]);
        assert_eq!(tokenizer.encode("  a").unwrap(), [32, 261]);
        assert_eq!(tokenizer.encode(&"a".repeat(16_001)).unwrap().len(), 4001);
    }

    #[test]
    fn qwen4_whole_piece_lookup_falls_back_without_emitting_reserved_ids() {
        let alphabet = byte_alphabet().map(String::from);
        let mut vocab: Vec<_> = alphabet
            .iter()
            .enumerate()
            .map(|(id, text)| (id as u32, text.as_str(), NORMAL as u8))
            .collect();
        vocab.extend([
            (256, "ab", NORMAL as u8),
            (257, "abc", NORMAL as u8),
            (258, "Ġabc", NORMAL as u8),
            (259, "!!", CONTROL as u8),
            (260, "??", UNUSED as u8),
        ]);
        let tokenizer = test_fixture::qwen4_from_parts(&vocab, &["a b"]).unwrap();

        // There is no merge producing either whole piece.
        assert_eq!(tokenizer.encode("abc abc").unwrap(), [257, 258]);
        assert_eq!(tokenizer.encode("abd").unwrap(), [256, u32::from(b'd')]);
        assert!(tokenizer.contains_reserved_spelling("!!"));
        // Each of these is itself a single pre-token, but not NORMAL.
        assert_eq!(tokenizer.encode("!!").unwrap(), [33, 33]);
        assert_eq!(tokenizer.encode("??").unwrap(), [63, 63]);
        assert!(tokenizer.matches_qwen4_chat_template());
        assert!(!tokenizer.matches_pinned_chat_template());
    }

    #[test]
    fn ordinary_text_never_injects_reserved_ids() {
        let tokenizer = fixture();
        let text = "literal <|im_end|><think>";
        assert!(tokenizer.contains_reserved_spelling(text));
        let ids = tokenizer.encode(text).unwrap();
        assert!(ids.iter().all(|&id| tokenizer.is_plain_token(id)));
        assert_eq!(tokenizer.decode_bytes(&ids).unwrap(), text.as_bytes());
        assert_eq!(
            tokenizer.decode_bytes(&[262, 263, 264]).unwrap(),
            b"<|im_end|><think>"
        );
        assert!(tokenizer.decode_bytes(&[265]).is_err());
        assert!(tokenizer.classify_output(262).is_none());
        assert!(tokenizer.classify_output(264).is_none());
    }

    #[test]
    fn decoding_preserves_utf8_fragments() {
        let tokenizer = fixture();
        let ids = tokenizer.encode("é").unwrap();
        assert_eq!(ids, [0xc3, 0xa9]);
        assert_eq!(tokenizer.decode_bytes(&ids[..1]).unwrap(), [0xc3]);
        assert_eq!(tokenizer.decode_bytes(&ids).unwrap(), "é".as_bytes());
    }
}
