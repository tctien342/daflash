//! The bounded YAML subset behind [`super::StartupOptions`]: two-space block
//! mappings, scalar values, `- ` block lists and `#` comments.
//!
//! Every unsupported construct fails instead of being approximated, and style
//! is semantic: a quoted scalar is never encoded back as a plain one.

use std::ops::Range;

use super::ConfigError;

/// Largest scalar this subset keeps; a longer value is rejected.
const MAX_SCALAR_BYTES: usize = 64 * 1024;
/// Largest document block. One row is one mapping entry or one list item.
const MAX_ROWS: usize = 4096;
/// Deepest nested block the subset parses.
const MAX_DEPTH: usize = 8;

#[derive(Debug, Clone)]
pub(super) struct Scalar {
    pub(super) text: String,
    /// `true` for an unquoted scalar; a quoted one stays quoted when encoded.
    pub(super) plain: bool,
    /// Byte range of the token in the parsed document. A quoted token includes
    /// its quotes, so replacing a span never has to deal with escapes.
    pub(super) span: Range<usize>,
}

/// Two scalars are equal when they carry the same text and style; where they
/// sit in a document is not part of the value.
impl PartialEq for Scalar {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text && self.plain == other.plain
    }
}

impl Eq for Scalar {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Node {
    Map(Vec<(String, Node)>),
    Seq(Vec<Scalar>),
    Scalar(Scalar),
}

/// One parsed document: the tree plus the token span of every scalar value in
/// a mapping, keyed by its dotted path in document order. A writer replaces a
/// value at its span and copies every other byte, so comments, quoting style
/// and unrelated settings survive unchanged.
pub(super) struct Document {
    pub(super) root: Node,
    pub(super) leaves: Vec<Leaf>,
}

pub(super) struct Leaf {
    pub(super) path: Vec<String>,
    pub(super) span: Range<usize>,
}

pub(super) fn parse(bytes: &[u8]) -> Result<Document, ConfigError> {
    let input = std::str::from_utf8(bytes)
        .map_err(|_| ConfigError::general("configuration is not UTF-8"))?;
    // A byte-order mark is skipped, so every span is shifted back into `bytes`.
    let (input, base) = match input.strip_prefix('\u{feff}') {
        Some(rest) => (rest, input.len() - rest.len()),
        None => (input, 0),
    };
    let rows = rows(input, base)?;
    let mut leaves = Vec::new();
    let Some(first) = rows.first() else {
        return Ok(Document {
            root: Node::Map(Vec::new()),
            leaves,
        });
    };
    if first.indent != 0 {
        return Err(ConfigError::at(
            first.number,
            "the first entry starts at column one",
        ));
    }
    let mut next = 0;
    let node = block(&rows, &mut next, 0, 0, &mut Vec::new(), &mut leaves)?;
    if next < rows.len() {
        return Err(ConfigError::at(
            rows[next].number,
            "the entry does not continue the enclosing block",
        ));
    }
    Ok(Document { root: node, leaves })
}

struct Row {
    indent: usize,
    text: String,
    number: u32,
    /// Byte offset of the trimmed content in the whole document.
    start: usize,
}

fn rows(input: &str, base: usize) -> Result<Vec<Row>, ConfigError> {
    let mut rows = Vec::new();
    let mut line = base;
    for (index, raw) in input.split('\n').enumerate() {
        let number = index as u32 + 1;
        let line_start = line;
        line += raw.len() + 1;
        let indent = raw.bytes().take_while(|byte| *byte == b' ').count();
        let content = raw[indent..].trim_end();
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        if content.starts_with('\t') || content.contains('\t') {
            return Err(ConfigError::at(number, "tabs are unsupported"));
        }
        if !indent.is_multiple_of(2) {
            return Err(ConfigError::at(
                number,
                "indentation is a multiple of two spaces",
            ));
        }
        if content == "---" || content == "..." {
            return Err(ConfigError::at(number, "document markers are unsupported"));
        }
        if rows.len() == MAX_ROWS {
            return Err(ConfigError::at(number, "document is too large"));
        }
        rows.push(Row {
            indent,
            text: strip_comment(content, number)?,
            number,
            start: line_start + indent,
        });
    }
    Ok(rows)
}

fn strip_comment(text: &str, number: u32) -> Result<String, ConfigError> {
    let bytes = text.as_bytes();
    let (mut single, mut double, mut index) = (false, false, 0);
    while index < bytes.len() {
        match bytes[index] {
            b'\\' if double => index += 1,
            b'\'' if !double => single = !single,
            b'"' if !single => double = !double,
            b'#' if !single && !double && index > 0 && bytes[index - 1] == b' ' => {
                return Ok(text[..index].trim_end().to_owned());
            }
            _ => {}
        }
        index += 1;
    }
    if single || double {
        return Err(ConfigError::at(number, "the quoted scalar is not closed"));
    }
    Ok(text.to_owned())
}

fn is_item(text: &str) -> bool {
    text == "-" || text.starts_with("- ")
}

fn block(
    rows: &[Row],
    next: &mut usize,
    indent: usize,
    depth: usize,
    path: &mut Vec<String>,
    leaves: &mut Vec<Leaf>,
) -> Result<Node, ConfigError> {
    if depth > MAX_DEPTH {
        return Err(ConfigError::at(rows[*next].number, "nesting is too deep"));
    }
    if is_item(&rows[*next].text) {
        sequence(rows, next, indent)
    } else {
        mapping(rows, next, indent, depth, path, leaves)
    }
}

fn sequence(rows: &[Row], next: &mut usize, indent: usize) -> Result<Node, ConfigError> {
    let mut items = Vec::new();
    while *next < rows.len() && rows[*next].indent == indent {
        let row = &rows[*next];
        if !is_item(&row.text) {
            return Err(ConfigError::at(
                row.number,
                "a list item and a mapping entry are mixed in one block",
            ));
        }
        let text = row.text[1..].trim();
        if text.is_empty() {
            return Err(ConfigError::at(row.number, "a list item is a scalar value"));
        }
        items.push(scalar(
            text,
            row.number,
            row.start + 1 + row.text[1..].len() - text.len(),
        )?);
        *next += 1;
    }
    if *next < rows.len() && rows[*next].indent > indent {
        return Err(ConfigError::at(
            rows[*next].number,
            "a nested block under a list item is unsupported",
        ));
    }
    Ok(Node::Seq(items))
}

fn mapping(
    rows: &[Row],
    next: &mut usize,
    indent: usize,
    depth: usize,
    path: &mut Vec<String>,
    leaves: &mut Vec<Leaf>,
) -> Result<Node, ConfigError> {
    let mut entries: Vec<(String, Node)> = Vec::new();
    while *next < rows.len() && rows[*next].indent == indent {
        let row = &rows[*next];
        if is_item(&row.text) {
            return Err(ConfigError::at(
                row.number,
                "a list item and a mapping entry are mixed in one block",
            ));
        }
        let (key, rest, rest_offset) = split_key(&row.text, row.number)?;
        if entries.iter().any(|(seen, _)| *seen == key) {
            return Err(ConfigError::at(
                row.number,
                "the key is defined twice in one mapping",
            ));
        }
        *next += 1;
        // The path names every enclosing key, so the writer can find the one
        // scalar it rewrites; parsing aborts on error, so it is scratch state.
        path.push(key.clone());
        let value = if rest.is_empty() {
            match rows.get(*next) {
                Some(child) if child.indent == indent + 2 => {
                    block(rows, next, child.indent, depth + 1, path, leaves)?
                }
                Some(child) if child.indent > indent => {
                    return Err(ConfigError::at(
                        child.number,
                        "a nested block indents by two more spaces",
                    ));
                }
                _ => return Err(ConfigError::at(row.number, "the key has no value")),
            }
        } else {
            let value = scalar(rest, row.number, row.start + rest_offset)?;
            leaves.push(Leaf {
                path: path.clone(),
                span: value.span.clone(),
            });
            Node::Scalar(value)
        };
        path.pop();
        entries.push((key, value));
    }
    if *next < rows.len() && rows[*next].indent > indent {
        return Err(ConfigError::at(
            rows[*next].number,
            "an unexpected indented block",
        ));
    }
    Ok(Node::Map(entries))
}

fn split_key(text: &str, number: u32) -> Result<(String, &str, usize), ConfigError> {
    let Some(colon) = text.find(':') else {
        return Err(ConfigError::at(
            number,
            "a mapping entry needs a key and a colon",
        ));
    };
    let key = &text[..colon];
    let rest = &text[colon + 1..];
    if !rest.is_empty() && !rest.starts_with(' ') {
        return Err(ConfigError::at(
            number,
            "the colon in a mapping entry is followed by a space",
        ));
    }
    if key.is_empty()
        || key.len() > 64
        || !key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
    {
        return Err(ConfigError::at(
            number,
            "a key is a plain name of ASCII letters, digits, underscore, dot or hyphen",
        ));
    }
    let value = rest.trim_start();
    Ok((key.to_owned(), value, colon + 1 + rest.len() - value.len()))
}

fn has_control(text: &str) -> bool {
    text.chars().any(char::is_control)
}

fn control_character(number: u32) -> ConfigError {
    ConfigError::at(number, "a value cannot contain a control character")
}

fn scalar(text: &str, number: u32, start: usize) -> Result<Scalar, ConfigError> {
    if text.len() > MAX_SCALAR_BYTES {
        return Err(ConfigError::at(number, "the scalar is larger than 64 KiB"));
    }
    if text.starts_with('\'') {
        return quoted_single(text, number, start);
    }
    if text.starts_with('"') {
        return quoted_double(text, number, start);
    }
    if matches!(
        text.as_bytes()[0],
        b'&' | b'*'
            | b'!'
            | b'|'
            | b'>'
            | b'%'
            | b'@'
            | b'`'
            | b'{'
            | b'['
            | b'}'
            | b']'
            | b'?'
            | b','
    ) {
        return Err(ConfigError::at(
            number,
            "anchors, aliases, tags, block scalars and flow collections are unsupported",
        ));
    }
    if is_item(text) {
        return Err(ConfigError::at(
            number,
            "a nested list under a scalar value is unsupported",
        ));
    }
    if text.contains(": ") || text.ends_with(':') {
        return Err(ConfigError::at(
            number,
            "the scalar is ambiguous without quotes",
        ));
    }
    if text.contains('#') {
        return Err(ConfigError::at(
            number,
            "a value cannot contain an unquoted hash",
        ));
    }
    if has_control(text) {
        return Err(control_character(number));
    }
    Ok(Scalar {
        text: text.to_owned(),
        plain: true,
        span: start..start + text.len(),
    })
}

fn quoted_single(text: &str, number: u32, start: usize) -> Result<Scalar, ConfigError> {
    let mut out = String::new();
    let mut chars = text.char_indices().skip(1);
    while let Some((_, c)) = chars.next() {
        if c != '\'' {
            if c.is_control() {
                return Err(control_character(number));
            }
            out.push(c);
            continue;
        }
        match chars.next() {
            Some((_, '\'')) => out.push('\''),
            Some(_) => {
                return Err(ConfigError::at(
                    number,
                    "a character follows the closing quote",
                ));
            }
            None => {
                return Ok(Scalar {
                    text: out,
                    plain: false,
                    span: start..start + text.len(),
                });
            }
        }
    }
    Err(ConfigError::at(number, "the quoted scalar is not closed"))
}

fn quoted_double(text: &str, number: u32, start: usize) -> Result<Scalar, ConfigError> {
    let mut out = String::new();
    let mut chars = text[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if chars.next().is_some() {
                    return Err(ConfigError::at(
                        number,
                        "a character follows the closing quote",
                    ));
                }
                return Ok(Scalar {
                    text: out,
                    plain: false,
                    span: start..start + text.len(),
                });
            }
            '\\' => match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(_) => return Err(ConfigError::at(number, "the escape is unsupported")),
                None => return Err(ConfigError::at(number, "the quoted scalar is not closed")),
            },
            c if c.is_control() => return Err(control_character(number)),
            c => out.push(c),
        }
    }
    Err(ConfigError::at(number, "the quoted scalar is not closed"))
}

/// Encode a tree in canonical form: two-space indentation, no comments, plain
/// scalars that parsed plain, quoted scalars that parsed quoted. Only the codec
/// fixtures call it here; the store owns the release write path.
#[cfg(test)]
pub(super) fn encode(node: &Node) -> String {
    let mut out = String::new();
    write_block(node, 0, &mut out);
    out
}

#[cfg(test)]
fn write_block(node: &Node, indent: usize, out: &mut String) {
    match node {
        Node::Map(entries) => {
            for (key, value) in entries {
                pad(indent, out);
                out.push_str(key);
                out.push(':');
                match value {
                    Node::Scalar(value) => {
                        out.push(' ');
                        out.push_str(&encode_scalar(value));
                        out.push('\n');
                    }
                    Node::Map(_) | Node::Seq(_) => {
                        out.push('\n');
                        write_block(value, indent + 2, out);
                    }
                }
            }
        }
        Node::Seq(items) => {
            for item in items {
                pad(indent, out);
                out.push_str("- ");
                out.push_str(&encode_scalar(item));
                out.push('\n');
            }
        }
        Node::Scalar(value) => {
            pad(indent, out);
            out.push_str(&encode_scalar(value));
            out.push('\n');
        }
    }
}

#[cfg(test)]
fn pad(indent: usize, out: &mut String) {
    out.extend(std::iter::repeat_n(' ', indent));
}

#[cfg(test)]
fn encode_scalar(value: &Scalar) -> String {
    if value.plain && plain_safe(&value.text) {
        return value.text.clone();
    }
    if value.text.contains(['\n', '\t']) {
        let mut out = String::from("\"");
        for c in value.text.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out.push('"');
        return out;
    }
    format!("'{}'", value.text.replace('\'', "''"))
}

#[cfg(test)]
fn plain_safe(text: &str) -> bool {
    !text.is_empty()
        && !text.starts_with(char::is_whitespace)
        && !text.ends_with(char::is_whitespace)
        && !text.contains(['\n', '\t', '#'])
        && !text.contains(": ")
        && !text.ends_with(':')
        && !matches!(
            text.as_bytes()[0],
            b'&' | b'*'
                | b'!'
                | b'|'
                | b'>'
                | b'%'
                | b'@'
                | b'`'
                | b'{'
                | b'['
                | b'}'
                | b']'
                | b'?'
                | b','
                | b'\''
                | b'"'
        )
        && !text.starts_with("- ")
        && text != "-"
}

impl Node {
    /// Entries of a mapping; a configuration document is a mapping.
    pub(super) fn mapping(&self) -> Option<&[(String, Node)]> {
        match self {
            Self::Map(entries) => Some(entries),
            _ => None,
        }
    }
}
