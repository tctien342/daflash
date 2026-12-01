//! AUX-03 datetime over the host IANA zoneinfo database.
//!
//! One call reads one bounded TZif file, applies its recorded transitions and,
//! beyond the last transition, the POSIX TZ rule in the TZif v2+ footer. It is
//! a conversion only: no clock read, no write and no cache, so the same instant
//! and zone always produce the same result.

use super::helpers::HelperError;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

const ZONEINFO_ROOT: &str = "/usr/share/zoneinfo";
const MAX_ZONE_NAME_BYTES: usize = 64;
const MAX_ZONE_FILE_BYTES: u64 = 64 * 1024;
const SECS_PER_DAY: i64 = 86_400;
/// tzfile(5) keeps every UT offset inside this bound; anything outside is corrupt.
const MAX_UTC_OFFSET: i32 = 26 * 3_600;
const SECS_PER_HOUR: i32 = 3_600;
/// The stamp never runs past this year, so every field fits.
const MAX_YEAR: i64 = 9_999;
/// POSIX bounds a rule time to -167:59:59..=167:59:59, so it can wrap a day.
const MAX_RULE_SECONDS: i64 = 167 * 3_600 + 59 * 60 + 59;

/// A local timestamp with its numeric UTC offset for one instant in `zone`.
pub(super) fn datetime(zone: &str, unix_seconds: i64) -> Result<String, HelperError> {
    stamp(&Tz::parse(&read_zone(zone)?)?, unix_seconds)
}

fn stamp(zone: &Tz, unix_seconds: i64) -> Result<String, HelperError> {
    let offset = zone.offset_at(unix_seconds)?;
    let local = unix_seconds
        .checked_add(i64::from(offset))
        .ok_or(HelperError::TimestampOutOfRange)?;
    Ok(format!(
        "{}{}",
        Civil::from_unix(local)?.stamp(),
        offset_stamp(offset)
    ))
}

/// Resolve an already-normalised IANA name under the zoneinfo root.
///
/// The name is checked lexically: no absolute path, no empty, `.` or `..`
/// component and no character that a zone name or a path separator cannot
/// carry. The resolved path must then stay beneath the canonical root, so an
/// in-tree symlink may point elsewhere in the tree but never out of it.
fn zone_path(zone: &str) -> Result<PathBuf, HelperError> {
    if zone.is_empty() || zone.len() > MAX_ZONE_NAME_BYTES {
        return Err(HelperError::InvalidZoneName);
    }
    let root = std::fs::canonicalize(ZONEINFO_ROOT).map_err(|_| HelperError::ZoneUnavailable)?;
    let mut path = root.clone();
    for component in zone.split('/') {
        if component.is_empty()
            || component == "."
            || component == ".."
            || !component
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'+'))
        {
            return Err(HelperError::InvalidZoneName);
        }
        path.push(component);
    }
    let resolved = std::fs::canonicalize(&path).map_err(|_| HelperError::ZoneUnavailable)?;
    if !resolved.starts_with(&root) {
        return Err(HelperError::InvalidZoneName);
    }
    Ok(resolved)
}

/// Read one regular zone file, never more than the cap, so a directory, a
/// device or a huge file cannot spend the caller's turn.
fn read_zone(zone: &str) -> Result<Vec<u8>, HelperError> {
    let file = File::open(zone_path(zone)?).map_err(|_| HelperError::ZoneUnavailable)?;
    let metadata = file.metadata().map_err(|_| HelperError::ZoneUnavailable)?;
    if !metadata.is_file() {
        return Err(HelperError::ZoneUnavailable);
    }
    if metadata.len() > MAX_ZONE_FILE_BYTES {
        return Err(HelperError::InvalidZoneData);
    }
    let mut bytes = Vec::new();
    file.take(MAX_ZONE_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| HelperError::ZoneUnavailable)?;
    if bytes.len() as u64 > MAX_ZONE_FILE_BYTES {
        return Err(HelperError::InvalidZoneData);
    }
    Ok(bytes)
}

struct Civil {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: i64,
}

impl Civil {
    fn from_unix(seconds: i64) -> Result<Self, HelperError> {
        let (year, month, day) = civil_from_days(seconds.div_euclid(SECS_PER_DAY));
        if !(1..=MAX_YEAR).contains(&year) {
            return Err(HelperError::TimestampOutOfRange);
        }
        let day_seconds = seconds.rem_euclid(SECS_PER_DAY);
        Ok(Self {
            year,
            month,
            day,
            hour: day_seconds / 3_600,
            minute: day_seconds % 3_600 / 60,
            second: day_seconds % 60,
        })
    }

    fn stamp(&self) -> String {
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

/// Seconds since the Unix epoch of a civil date (Hinnant's `days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let shifted_month = if month > 2 { month - 3 } else { month + 9 };
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let day_of_era = days - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// Weekday of a day count, 0 = Sunday.
fn weekday(days: i64) -> i64 {
    (days + 4).rem_euclid(7)
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// `+HH:MM`, with `:SS` only for the historical offsets that need it.
fn offset_stamp(offset: i32) -> String {
    let magnitude = offset.unsigned_abs();
    let sign = if offset < 0 { '-' } else { '+' };
    let (hours, minutes, seconds) = (
        magnitude / SECS_PER_HOUR as u32,
        magnitude % SECS_PER_HOUR as u32 / 60,
        magnitude % 60,
    );
    if seconds == 0 {
        format!("{sign}{hours:02}:{minutes:02}")
    } else {
        format!("{sign}{hours:02}:{minutes:02}:{seconds:02}")
    }
}

#[derive(Clone, Copy)]
struct Counts {
    isutcnt: usize,
    isstdcnt: usize,
    leapcnt: usize,
    timecnt: usize,
    typecnt: usize,
    charcnt: usize,
}

struct Header {
    version: u8,
    counts: Counts,
}

impl Header {
    fn parse(reader: &mut Reader<'_>) -> Result<Self, HelperError> {
        if reader.take(4)? != b"TZif" {
            return Err(HelperError::InvalidZoneData);
        }
        let version = reader.u8()?;
        if version != 0 && !(b'2'..=b'4').contains(&version) {
            return Err(HelperError::InvalidZoneData);
        }
        reader.take(15)?;
        let counts = Counts {
            isutcnt: reader.u32()? as usize,
            isstdcnt: reader.u32()? as usize,
            leapcnt: reader.u32()? as usize,
            timecnt: reader.u32()? as usize,
            typecnt: reader.u32()? as usize,
            charcnt: reader.u32()? as usize,
        };
        // This tool works in POSIX time; `right/` files with leap records would be
        // silently misread, so their presence rejects the file.
        if counts.leapcnt != 0 {
            return Err(HelperError::InvalidZoneData);
        }
        Ok(Self { version, counts })
    }
}

/// Bounded big-endian cursor; every read is checked against the file length.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], HelperError> {
        let end = self
            .at
            .checked_add(count)
            .ok_or(HelperError::InvalidZoneData)?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or(HelperError::InvalidZoneData)?;
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, HelperError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, HelperError> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

struct Tz {
    times: Vec<i64>,
    types: Vec<usize>,
    offsets: Vec<i32>,
    footer: Option<PosixTz>,
}

impl Tz {
    fn parse(bytes: &[u8]) -> Result<Self, HelperError> {
        let mut reader = Reader { bytes, at: 0 };
        let header = Header::parse(&mut reader)?;
        if header.version < b'2' {
            return Self::read_block(&mut reader, header.counts, false);
        }
        // A v2+ file repeats the header and data with 64-bit times, then a footer.
        skip_block(&mut reader, header.counts)?;
        let wide = Header::parse(&mut reader)?;
        let mut zone = Self::read_block(&mut reader, wide.counts, true)?;
        zone.footer = PosixTz::parse_footer(&mut reader)?;
        Ok(zone)
    }

    fn read_block(
        reader: &mut Reader<'_>,
        counts: Counts,
        wide: bool,
    ) -> Result<Self, HelperError> {
        let time_width = if wide { 8 } else { 4 };
        if counts.typecnt == 0 {
            return Err(HelperError::InvalidZoneData);
        }
        let time_bytes = reader.take(checked_mul(counts.timecnt, time_width)?)?;
        let mut times = Vec::with_capacity(counts.timecnt);
        for chunk in time_bytes.chunks_exact(time_width) {
            times.push(if wide {
                i64::from_be_bytes(chunk.try_into().map_err(|_| HelperError::InvalidZoneData)?)
            } else {
                i64::from(i32::from_be_bytes(
                    chunk.try_into().map_err(|_| HelperError::InvalidZoneData)?,
                ))
            });
        }
        if times.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(HelperError::InvalidZoneData);
        }
        let types: Vec<usize> = reader
            .take(counts.timecnt)?
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                (index < counts.typecnt)
                    .then_some(index)
                    .ok_or(HelperError::InvalidZoneData)
            })
            .collect::<Result<_, _>>()?;
        let type_bytes = reader.take(checked_mul(counts.typecnt, 6)?)?;
        let mut offsets = Vec::with_capacity(counts.typecnt);
        for record in type_bytes.as_chunks::<6>().0 {
            let offset = i32::from_be_bytes([record[0], record[1], record[2], record[3]]);
            if offset.unsigned_abs() > MAX_UTC_OFFSET as u32
                || record[4] > 1
                || record[5] as usize >= counts.charcnt
            {
                return Err(HelperError::InvalidZoneData);
            }
            offsets.push(offset);
        }
        reader.take(counts.charcnt)?;
        reader.take(counts.isstdcnt)?;
        reader.take(counts.isutcnt)?;
        Ok(Self {
            times,
            types,
            offsets,
            footer: None,
        })
    }

    fn offset_at(&self, unix_seconds: i64) -> Result<i32, HelperError> {
        let after_last = self.times.last().is_none_or(|&last| unix_seconds > last);
        if after_last {
            // Only the footer can describe a time past the recorded transitions.
            return match &self.footer {
                Some(footer) => footer.offset_at(unix_seconds),
                // No rule and no transition: the last recorded local time type holds.
                None => Ok(self.offsets[self.types.last().copied().unwrap_or(0)]),
            };
        }
        let index = self
            .times
            .partition_point(|&transition| transition <= unix_seconds);
        // Before the first transition the local time type 0 applies.
        let type_index = index.checked_sub(1).map_or(0, |index| self.types[index]);
        Ok(self.offsets[type_index])
    }
}

fn checked_mul(count: usize, width: usize) -> Result<usize, HelperError> {
    count.checked_mul(width).ok_or(HelperError::InvalidZoneData)
}

/// The 32-bit block of a v2+ file is superseded by the 64-bit one.
fn skip_block(reader: &mut Reader<'_>, counts: Counts) -> Result<(), HelperError> {
    reader.take(checked_mul(counts.timecnt, 4)?)?;
    reader.take(counts.timecnt)?;
    reader.take(checked_mul(counts.typecnt, 6)?)?;
    reader.take(counts.charcnt)?;
    reader.take(counts.isstdcnt)?;
    reader.take(counts.isutcnt)?;
    Ok(())
}

/// The POSIX TZ rule from a TZif v2+ footer, e.g. `CET-1CEST,M3.5.0,M10.5.0/3`.
///
/// Every offset in this string uses the POSIX sign, which is the opposite of the
/// UT offset stored in the transition table. Only the ordinary rule forms
/// (`Jn`, `n`, `Mm.w.d` with an optional transition time) occur in IANA files;
/// anything else rejects the whole file instead of guessing an offset.
struct PosixTz {
    standard: i32,
    daylight: Option<Daylight>,
}

struct Daylight {
    offset: i32,
    start: Rule,
    end: Rule,
}

struct Rule {
    date: RuleDate,
    /// Local seconds after midnight, normally 02:00, possibly negative or past a day.
    at: i64,
}

enum RuleDate {
    /// 1..=365, never counting February 29.
    JulianNoLeap(i64),
    /// 0..=365, counting February 29.
    JulianDay(i64),
    /// Month 1..=12, week 1..=5 (5 is the last), weekday 0 = Sunday.
    Month(i64, i64, i64),
}

impl PosixTz {
    fn parse_footer(reader: &mut Reader<'_>) -> Result<Option<Self>, HelperError> {
        if reader.u8()? != b'\n' {
            return Err(HelperError::InvalidZoneData);
        }
        let mut text = Vec::new();
        loop {
            match reader.u8()? {
                b'\n' => break,
                byte => text.push(byte),
            }
        }
        let text = std::str::from_utf8(&text).map_err(|_| HelperError::InvalidZoneData)?;
        // An empty footer means the last recorded transition applies from then on.
        if text.is_empty() {
            return Ok(None);
        }
        Self::parse(text)
            .map(Some)
            .ok_or(HelperError::InvalidZoneData)
    }

    fn parse(text: &str) -> Option<Self> {
        let mut scanner = Scanner {
            bytes: text.as_bytes(),
            at: 0,
        };
        scanner.name()?;
        let standard = posix_offset(&mut scanner)?;
        if scanner.at == text.len() {
            return Some(Self {
                standard,
                daylight: None,
            });
        }
        // A DST name follows; its offset defaults to one hour ahead of standard.
        scanner.name()?;
        let daylight_offset = match scanner.peek() {
            Some(byte) if byte.is_ascii_digit() || byte == b'+' || byte == b'-' => {
                posix_offset(&mut scanner)?
            }
            _ => standard + SECS_PER_HOUR,
        };
        let (start, end) = if scanner.eat(b',') {
            let start = posix_rule(&mut scanner)?;
            if !scanner.eat(b',') {
                return None;
            }
            let end = posix_rule(&mut scanner)?;
            (start, end)
        } else {
            // POSIX default rules: start 02:00 on the second Sunday in March,
            // end 02:00 on the first Sunday in November.
            (
                Rule {
                    date: RuleDate::Month(3, 2, 0),
                    at: 2 * i64::from(SECS_PER_HOUR),
                },
                Rule {
                    date: RuleDate::Month(11, 1, 0),
                    at: 2 * i64::from(SECS_PER_HOUR),
                },
            )
        };
        (scanner.at == text.len()).then_some(Self {
            standard,
            daylight: Some(Daylight {
                offset: daylight_offset,
                start,
                end,
            }),
        })
    }

    fn offset_at(&self, unix_seconds: i64) -> Result<i32, HelperError> {
        let Some(daylight) = &self.daylight else {
            return Ok(self.standard);
        };
        // The year of the standard local time; the neighbouring years cover a
        // southern-hemisphere ordering and the turn of the year.
        let local = unix_seconds
            .checked_add(i64::from(self.standard))
            .ok_or(HelperError::TimestampOutOfRange)?;
        let year = civil_from_days(local.div_euclid(SECS_PER_DAY)).0;
        let mut latest: Option<(i64, i32)> = None;
        for year in [year - 1, year, year + 1] {
            for (start, offset) in [
                (
                    daylight.start.instant(year, self.standard)?,
                    daylight.offset,
                ),
                (daylight.end.instant(year, daylight.offset)?, self.standard),
            ] {
                if start <= unix_seconds && latest.is_none_or(|(latest, _)| start > latest) {
                    latest = Some((start, offset));
                }
            }
        }
        Ok(latest.map_or(self.standard, |(_, offset)| offset))
    }
}

impl Rule {
    /// The UT instant of this rule in `year`, subtracted by the offset in force
    /// before the transition.
    fn instant(&self, year: i64, before: i32) -> Result<i64, HelperError> {
        let days = match self.date {
            RuleDate::Month(month, week, day) => {
                let first = days_from_civil(year, month, 1);
                let mut day_of_month = 1 + (day - weekday(first)).rem_euclid(7) + (week - 1) * 7;
                if day_of_month > days_in_month(year, month) {
                    day_of_month -= 7;
                }
                first + day_of_month - 1
            }
            RuleDate::JulianDay(day) => days_from_civil(year, 1, 1) + day,
            RuleDate::JulianNoLeap(day) => {
                // January 1st offset one, without a February 29 entry.
                let mut remaining = day - 1;
                let mut month = 1;
                while remaining
                    >= if month == 2 {
                        28
                    } else {
                        days_in_month(year, month)
                    }
                {
                    remaining -= if month == 2 {
                        28
                    } else {
                        days_in_month(year, month)
                    };
                    month += 1;
                }
                days_from_civil(year, month, 1) + remaining
            }
        };
        days.checked_mul(SECS_PER_DAY)
            .and_then(|midnight| midnight.checked_add(self.at))
            .and_then(|local| local.checked_sub(i64::from(before)))
            .ok_or(HelperError::TimestampOutOfRange)
    }
}

struct Scanner<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Scanner<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn eat(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    /// An unquoted alphabetic name of at least three characters or a `<...>` one.
    fn name(&mut self) -> Option<()> {
        if self.eat(b'<') {
            let start = self.at;
            while let Some(byte) = self.peek() {
                if byte == b'>' {
                    break;
                }
                if !(byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'-') {
                    return None;
                }
                self.at += 1;
            }
            return (self.at > start && self.eat(b'>')).then_some(());
        }
        let start = self.at;
        while self.peek().is_some_and(|byte| byte.is_ascii_alphabetic()) {
            self.at += 1;
        }
        (self.at - start >= 3).then_some(())
    }

    /// A decimal number, saturating well past any value this parser accepts.
    fn number(&mut self) -> Option<i64> {
        let start = self.at;
        let mut value = 0i64;
        while let Some(byte) = self.peek() {
            if !byte.is_ascii_digit() {
                break;
            }
            value = (value * 10 + i64::from(byte - b'0')).min(1_000_000);
            self.at += 1;
        }
        (self.at > start).then_some(value)
    }

    /// `[+-]hh[:mm[:ss]]` in seconds; minutes and seconds must be below 60.
    fn clock(&mut self) -> Option<i64> {
        let sign = if self.eat(b'-') {
            -1
        } else {
            self.eat(b'+');
            1
        };
        let hours = self.number()?;
        let mut seconds = hours * 3_600;
        if self.eat(b':') {
            let minutes = self.number()?;
            if minutes >= 60 {
                return None;
            }
            seconds += minutes * 60;
            if self.eat(b':') {
                let seconds_of_minute = self.number()?;
                if seconds_of_minute >= 60 {
                    return None;
                }
                seconds += seconds_of_minute;
            }
        }
        Some(sign * seconds)
    }
}

/// A POSIX offset, converted to the UT offset the rest of this module uses.
fn posix_offset(scanner: &mut Scanner<'_>) -> Option<i32> {
    let seconds = scanner.clock()?;
    if !(-(MAX_UTC_OFFSET as i64)..=(MAX_UTC_OFFSET as i64)).contains(&seconds) {
        return None;
    }
    Some(-(seconds as i32))
}

fn posix_rule(scanner: &mut Scanner<'_>) -> Option<Rule> {
    let date = if scanner.eat(b'J') {
        let day = scanner.number()?;
        if !(1..=365).contains(&day) {
            return None;
        }
        RuleDate::JulianNoLeap(day)
    } else if scanner.eat(b'M') {
        let month = scanner.number()?;
        if !scanner.eat(b'.') {
            return None;
        }
        let week = scanner.number()?;
        if !scanner.eat(b'.') {
            return None;
        }
        let day = scanner.number()?;
        if !(1..=12).contains(&month) || !(1..=5).contains(&week) || !(0..=6).contains(&day) {
            return None;
        }
        RuleDate::Month(month, week, day)
    } else {
        let day = scanner.number()?;
        if day > 365 {
            return None;
        }
        RuleDate::JulianDay(day)
    };
    let at = if scanner.eat(b'/') {
        let seconds = scanner.clock()?;
        if !(-MAX_RULE_SECONDS..=MAX_RULE_SECONDS).contains(&seconds) {
            return None;
        }
        seconds
    } else {
        2 * i64::from(SECS_PER_HOUR)
    };
    Some(Rule { date, at })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A TZif file with a single shared abbreviation: `indices[n]` is the local
    /// time type selected by `times[n]`.
    fn tzif(
        version: u8,
        times: &[i64],
        indices: &[u8],
        types: &[(i32, bool)],
        footer: &str,
    ) -> Vec<u8> {
        let wide = version >= b'2';
        let mut bytes = Vec::new();
        block(&mut bytes, version, times, indices, types, false);
        if wide {
            block(&mut bytes, version, times, indices, types, true);
            bytes.push(b'\n');
            bytes.extend_from_slice(footer.as_bytes());
            bytes.push(b'\n');
        }
        bytes
    }

    fn block(
        bytes: &mut Vec<u8>,
        version: u8,
        times: &[i64],
        indices: &[u8],
        types: &[(i32, bool)],
        wide: bool,
    ) {
        bytes.extend_from_slice(b"TZif");
        bytes.push(version);
        bytes.extend_from_slice(&[0; 15]);
        for count in [0u32, 0, 0, times.len() as u32, types.len() as u32, 1] {
            bytes.extend_from_slice(&count.to_be_bytes());
        }
        for &time in times {
            if wide {
                bytes.extend_from_slice(&time.to_be_bytes());
            } else {
                bytes.extend_from_slice(&(time as i32).to_be_bytes());
            }
        }
        bytes.extend_from_slice(indices);
        for &(offset, isdst) in types {
            bytes.extend_from_slice(&offset.to_be_bytes());
            bytes.push(u8::from(isdst));
            bytes.push(0);
        }
        bytes.push(0);
    }

    #[test]
    fn footer_rules_cover_both_hemispheres_and_year_boundaries() {
        // Europe/Berlin: +01:00 standard, +02:00 from the last Sunday in March.
        let berlin = tzif(
            b'2',
            &[],
            &[],
            &[(3_600, false), (7_200, true)],
            "CET-1CEST,M3.5.0,M10.5.0/3",
        );
        assert_eq!(
            datetime_bytes(&berlin, 1_711_846_800),
            Ok("2024-03-31T03:00:00+02:00".to_owned())
        );
        assert_eq!(
            datetime_bytes(&berlin, 1_711_846_799),
            Ok("2024-03-31T01:59:59+01:00".to_owned())
        );
        assert_eq!(
            datetime_bytes(&berlin, 2_224_756_800),
            Ok("2040-07-01T14:00:00+02:00".to_owned())
        );
        assert_eq!(
            datetime_bytes(&berlin, 2_210_241_600),
            Ok("2040-01-15T13:00:00+01:00".to_owned())
        );

        // Australia/Sydney: +10:00 standard, +11:00 from the first Sunday in October.
        let sydney = tzif(
            b'2',
            &[],
            &[],
            &[(36_000, false), (39_600, true)],
            "AEST-10AEDT,M10.1.0,M4.1.0/3",
        );
        assert_eq!(
            datetime_bytes(&sydney, 2_052_475_200),
            Ok("2035-01-15T23:00:00+11:00".to_owned())
        );
        assert_eq!(
            datetime_bytes(&sydney, 2_066_904_000),
            Ok("2035-07-01T22:00:00+10:00".to_owned())
        );
    }

    #[test]
    fn signed_footer_rule_times_are_applied() {
        // America/Nuuk shape: the transitions happen at 22:00 and 23:00 on the
        // previous local day, so both rule times are negative.
        let nuuk = tzif(
            b'2',
            &[],
            &[],
            &[(3_600, false), (7_200, true)],
            "CET-1CEST,M3.5.0/-2,M10.5.0/-1",
        );
        for (seconds, expected) in [
            (1_711_832_399, "2024-03-30T21:59:59+01:00"),
            (1_711_832_400, "2024-03-30T23:00:00+02:00"),
            (1_729_976_399, "2024-10-26T22:59:59+02:00"),
            (1_729_976_400, "2024-10-26T22:00:00+01:00"),
        ] {
            assert_eq!(
                datetime_bytes(&nuuk, seconds),
                Ok(expected.to_owned()),
                "{seconds}"
            );
        }
    }

    #[test]
    fn type_zero_applies_before_the_first_transition() {
        // Type 0 is the daylight type here, so this only passes if the pre-first
        // transition period uses local time type 0 rather than a standard type.
        let file = tzif(
            b'2',
            &[1_000_000],
            &[1],
            &[(7_200, true), (3_600, false)],
            "",
        );
        let zone = Tz::parse(&file).unwrap();
        assert_eq!(
            [999_999, 1_000_000, 25_000_000].map(|seconds| zone.offset_at(seconds).unwrap()),
            [7_200, 3_600, 3_600]
        );
    }

    #[test]
    fn recorded_transitions_win_over_the_footer_and_v1_files_hold_their_last_type() {
        // Deliberately inverted records: this file says standard through March and
        // daylight from October, which the Berlin footer answers the other way
        // round. A recorded transition must win over the footer rule.
        let file = tzif(
            b'2',
            &[1_711_846_800, 1_729_990_800],
            &[0, 1],
            &[(3_600, false), (7_200, true)],
            "CET-1CEST,M3.5.0,M10.5.0/3",
        );
        let zone = Tz::parse(&file).unwrap();
        assert_eq!(
            [
                1_711_846_799,
                1_711_846_800,
                1_720_000_000,
                1_729_990_799,
                1_729_990_800,
                2_224_756_800,
            ]
            .map(|seconds| zone.offset_at(seconds).unwrap()),
            [3_600, 3_600, 3_600, 3_600, 7_200, 7_200]
        );

        // A v1 file has no footer, so its last recorded type holds afterwards.
        let v1 = tzif(
            b'\0',
            &[1_000_000, 2_000_000],
            &[0, 1],
            &[(3_600, false), (7_200, true)],
            "",
        );
        let zone = Tz::parse(&v1).unwrap();
        assert_eq!(
            [999_999, 1_000_000, 1_999_999, 2_000_000, 25_000_000]
                .map(|seconds| zone.offset_at(seconds).unwrap()),
            [3_600, 3_600, 3_600, 7_200, 7_200]
        );

        // No footer rule and no transitions: the only type applies.
        let fixed = tzif(b'2', &[], &[], &[(-34_532, false)], "");
        assert_eq!(Tz::parse(&fixed).unwrap().offset_at(0), Ok(-34_532));
    }

    fn datetime_bytes(bytes: &[u8], unix_seconds: i64) -> Result<String, HelperError> {
        stamp(&Tz::parse(bytes)?, unix_seconds)
    }

    #[test]
    fn corrupt_files_are_rejected_not_guessed() {
        let good = tzif(
            b'2',
            &[1_000_000, 2_000_000],
            &[0, 1],
            &[(3_600, false), (7_200, true)],
            "CET-1CEST,M3.5.0,M10.5.0/3",
        );
        assert_eq!(Tz::parse(&[]).err(), Some(HelperError::InvalidZoneData));
        assert_eq!(Tz::parse(b"TZif").err(), Some(HelperError::InvalidZoneData));
        assert!(Tz::parse(&good).is_ok());
        assert!(Tz::parse(&good[..good.len() - 1]).is_err());
        assert!(Tz::parse(&good[..good.len() / 2]).is_err());

        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            Tz::parse(&bad_magic).err(),
            Some(HelperError::InvalidZoneData)
        );

        let unsorted = tzif(
            b'2',
            &[2_000_000, 1_000_000],
            &[0, 1],
            &[(3_600, false), (7_200, true)],
            "CET-1CEST,M3.5.0,M10.5.0/3",
        );
        assert_eq!(
            Tz::parse(&unsorted).err(),
            Some(HelperError::InvalidZoneData)
        );

        let no_types = tzif(b'2', &[], &[], &[], "");
        assert_eq!(
            Tz::parse(&no_types).err(),
            Some(HelperError::InvalidZoneData)
        );

        let broken_footer = tzif(
            b'2',
            &[],
            &[],
            &[(3_600, false), (7_200, true)],
            "CET-1CEST,M3.5.0",
        );
        assert_eq!(
            Tz::parse(&broken_footer).err(),
            Some(HelperError::InvalidZoneData)
        );

        let out_of_range = tzif(b'2', &[], &[], &[(MAX_UTC_OFFSET + 1, false)], "");
        assert_eq!(
            Tz::parse(&out_of_range).err(),
            Some(HelperError::InvalidZoneData)
        );

        // A leap-bearing header is rejected up front: this tool works in POSIX
        // time and must not silently misread a `right/` file.
        let mut leap = b"TZif2".to_vec();
        leap.extend_from_slice(&[0; 15]);
        for count in [0u32, 0, 1, 0, 1, 1] {
            leap.extend_from_slice(&count.to_be_bytes());
        }
        assert_eq!(Tz::parse(&leap).err(), Some(HelperError::InvalidZoneData));

        // A rule time needs valid minute and second fields inside the POSIX range.
        for footer in [
            "CET-1CEST,M3.5.0,M10.5.0/2:75",
            "CET-1CEST,M3.5.0,M10.5.0/3:00:75",
            "CET-1CEST,M3.5.0,M10.5.0/168:00:00",
            "CET-1CEST,M3.5.0/-168:00:00,M10.5.0/3",
        ] {
            let file = tzif(b'2', &[], &[], &[(3_600, false), (7_200, true)], footer);
            assert_eq!(
                Tz::parse(&file).err(),
                Some(HelperError::InvalidZoneData),
                "{footer}"
            );
        }
        assert!(PosixTz::parse("CET-1CEST,M3.5.0/-167:59:59,M10.5.0/167:59:59").is_some());
    }

    #[test]
    fn zone_names_cannot_leave_the_zoneinfo_root() {
        if std::fs::canonicalize(ZONEINFO_ROOT).is_ok() {
            let root = std::fs::canonicalize(ZONEINFO_ROOT).unwrap();
            assert_eq!(zone_path("Europe/Berlin"), Ok(root.join("Europe/Berlin")));
            // An in-tree symlink may resolve, but only inside the tree.
            let utc = zone_path("UTC").unwrap();
            assert!(utc.starts_with(&root), "{utc:?}");
        }
        for rejected in [
            "",
            "/etc/passwd",
            "../etc/passwd",
            "Europe/../../etc/passwd",
            "Europe/./Berlin",
            "Europe//Berlin",
            "Europe/Berlin/",
            "Europe\\Berlin",
            "Europe/Berlin\0",
            "Europe Berl in",
        ] {
            assert_eq!(
                zone_path(rejected),
                Err(HelperError::InvalidZoneName),
                "{rejected:?}"
            );
        }
        let long = "z".repeat(MAX_ZONE_NAME_BYTES + 1);
        assert_eq!(zone_path(&long), Err(HelperError::InvalidZoneName));
    }

    #[test]
    fn timestamps_outside_the_formattable_range_are_rejected() {
        let utc = tzif(b'2', &[], &[], &[(0, false)], "UTC0");
        assert_eq!(
            datetime_bytes(&utc, 253_402_300_799),
            Ok("9999-12-31T23:59:59+00:00".to_owned())
        );
        assert_eq!(
            datetime_bytes(&utc, 253_402_300_800),
            Err(HelperError::TimestampOutOfRange)
        );
        assert_eq!(
            datetime_bytes(&utc, i64::MIN),
            Err(HelperError::TimestampOutOfRange)
        );

        // The footer path adds a positive standard offset, which must not overflow.
        let dst = tzif(
            b'2',
            &[],
            &[],
            &[(3_600, false), (7_200, true)],
            "CET-1CEST,M3.5.0,M10.5.0/3",
        );
        assert_eq!(
            datetime_bytes(&dst, i64::MAX),
            Err(HelperError::TimestampOutOfRange)
        );
        assert_eq!(
            datetime_bytes(&dst, i64::MIN),
            Err(HelperError::TimestampOutOfRange)
        );
        assert_eq!(
            datetime_bytes(&utc, i64::MAX),
            Err(HelperError::TimestampOutOfRange)
        );
        assert_eq!(
            datetime_bytes(&utc, 0),
            Ok("1970-01-01T00:00:00+00:00".to_owned())
        );
        assert_eq!(
            datetime_bytes(&utc, -1),
            Ok("1969-12-31T23:59:59+00:00".to_owned())
        );
    }

    #[test]
    fn host_zoneinfo_is_read_through_the_same_path_as_the_registry() {
        const BERLIN: &str = "/usr/share/zoneinfo/Europe/Berlin";
        if !std::path::Path::new(BERLIN).exists() {
            return;
        }
        assert_eq!(
            datetime("Europe/Berlin", 1_711_846_800),
            Ok("2024-03-31T03:00:00+02:00".to_owned())
        );
        assert_eq!(
            datetime("Europe/Berlin", 1_711_846_799),
            Ok("2024-03-31T01:59:59+01:00".to_owned())
        );
        // Past every recorded transition: only the TZif footer rule can answer.
        assert_eq!(
            datetime("Europe/Berlin", 2_224_756_800),
            Ok("2040-07-01T14:00:00+02:00".to_owned())
        );
        assert_eq!(
            datetime("Europe/Berlin", 2_210_241_600),
            Ok("2040-01-15T13:00:00+01:00".to_owned())
        );
        if std::path::Path::new("/usr/share/zoneinfo/Etc/UTC").exists() {
            assert_eq!(
                datetime("Etc/UTC", 0),
                Ok("1970-01-01T00:00:00+00:00".to_owned())
            );
        }
        assert_eq!(
            datetime("Europe/Nowhere", 0),
            Err(HelperError::ZoneUnavailable)
        );
        // A directory resolves inside the tree but is not a zone file.
        assert_eq!(datetime("Europe", 0), Err(HelperError::ZoneUnavailable));
        assert_eq!(
            datetime("../etc/passwd", 0),
            Err(HelperError::InvalidZoneName)
        );
    }
}
