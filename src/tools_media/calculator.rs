//! AUX-02: exact rational calculator for private tool calls.
//!
//! Standard library only. One call evaluates one expression and enforces every
//! contract limit locally: 2048 characters, 256 nodes, nesting depth 64 and
//! 4096-bit numerators and denominators. Exponentiation and combinatorics
//! estimate their cost from bit lengths before doing the work, so an oversized
//! expression fails without allocating a huge value. A `$<id>` reference reads
//! only an earlier successful result through the resolver; a missing value names
//! its ID, and the dependent item fails on its own.

use std::cmp::Ordering;
use std::fmt;

pub(crate) const MAX_EXPRESSION_CHARS: usize = 2048;
pub(crate) const MAX_NODES: usize = 256;
pub(crate) const MAX_DEPTH: usize = 64;
pub(crate) const MAX_BITS: u64 = 4096;

/// Item-local failure. Nothing here aborts a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum CalcError {
    ExpressionTooLong,
    TooManyNodes,
    TooDeep,
    Syntax,
    DivisionByZero,
    FractionalExponent,
    /// The estimated result exceeds the 4096-bit cap; rejected before the work.
    CostExceeded,
    /// A computed value exceeded the 4096-bit numerator or denominator cap.
    Overflow,
    /// `gcd`/`lcm`/`comb`/`perm` operands outside their domain.
    InvalidArgument,
    /// A `$<id>` reference that the batch did not resolve to a value.
    MissingValue(u64),
}

/// A normalized exact rational: reduced, positive denominator, zero unsigned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Rational {
    negative: bool,
    /// Magnitude; the sign lives in `negative`.
    numerator: BigUint,
    denominator: BigUint,
}

impl fmt::Display for Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.negative {
            formatter.write_str("-")?;
        }
        formatter.write_str(&self.numerator.to_decimal())?;
        if self.denominator != BigUint::from_u64(1) {
            formatter.write_str("/")?;
            formatter.write_str(&self.denominator.to_decimal())?;
        }
        Ok(())
    }
}

impl Rational {
    fn zero() -> Self {
        Self {
            negative: false,
            numerator: BigUint::zero(),
            denominator: BigUint::from_u64(1),
        }
    }

    fn one() -> Self {
        Self {
            negative: false,
            numerator: BigUint::from_u64(1),
            denominator: BigUint::from_u64(1),
        }
    }

    fn from_parts(
        negative: bool,
        numerator: BigUint,
        denominator: BigUint,
    ) -> Result<Self, CalcError> {
        let mut value = Self {
            negative,
            numerator,
            denominator,
        };
        value.normalize()?;
        Ok(value)
    }

    /// Reduce to the canonical form and enforce the numerator/denominator cap.
    fn normalize(&mut self) -> Result<(), CalcError> {
        if self.denominator.is_zero() {
            return Err(CalcError::DivisionByZero);
        }
        if self.numerator.is_zero() {
            self.negative = false;
            self.denominator = BigUint::from_u64(1);
        } else {
            let divisor = gcd(self.numerator.clone(), self.denominator.clone());
            if divisor != BigUint::from_u64(1) {
                self.numerator = self.numerator.div_rem(&divisor).0;
                self.denominator = self.denominator.div_rem(&divisor).0;
            }
        }
        if self.numerator.bit_len() > MAX_BITS || self.denominator.bit_len() > MAX_BITS {
            return Err(CalcError::Overflow);
        }
        Ok(())
    }

    /// Parse the canonical decimal form `Display` emits, so a value reused from
    /// a durable record is exact. Any other text, or a value outside the caps,
    /// is refused.
    pub(super) fn from_canonical(text: &str) -> Option<Self> {
        let (negative, digits) = match text.strip_prefix('-') {
            Some(digits) => (true, digits),
            None => (false, text),
        };
        let (numerator, denominator) = match digits.split_once('/') {
            Some((numerator, denominator)) => (numerator, Some(denominator)),
            None => (digits, None),
        };
        let numerator = decimal(numerator)?;
        let denominator = match denominator {
            Some(denominator) => decimal(denominator)?,
            None => BigUint::from_u64(1),
        };
        let value = Self::from_parts(negative, numerator, denominator).ok()?;
        // Accept only the one form `Display` emits, so a parsed value is canonical.
        (value.to_string() == text).then_some(value)
    }

    fn neg(&self) -> Self {
        let mut value = self.clone();
        if !value.numerator.is_zero() {
            value.negative = !value.negative;
        }
        value
    }

    fn add(&self, other: &Self) -> Result<Self, CalcError> {
        let left = self.numerator.mul(&other.denominator);
        let right = other.numerator.mul(&self.denominator);
        let denominator = self.denominator.mul(&other.denominator);
        if self.negative == other.negative {
            return Self::from_parts(self.negative, left.add(&right), denominator);
        }
        match left.cmp(&right) {
            Ordering::Equal => Ok(Self::zero()),
            Ordering::Greater => Self::from_parts(self.negative, left.sub(&right), denominator),
            Ordering::Less => Self::from_parts(other.negative, right.sub(&left), denominator),
        }
    }

    fn sub(&self, other: &Self) -> Result<Self, CalcError> {
        self.add(&other.neg())
    }

    fn mul(&self, other: &Self) -> Result<Self, CalcError> {
        Self::from_parts(
            self.negative != other.negative,
            self.numerator.mul(&other.numerator),
            self.denominator.mul(&other.denominator),
        )
    }

    fn div(&self, other: &Self) -> Result<Self, CalcError> {
        if other.numerator.is_zero() {
            return Err(CalcError::DivisionByZero);
        }
        Self::from_parts(
            self.negative != other.negative,
            self.numerator.mul(&other.denominator),
            self.denominator.mul(&other.numerator),
        )
    }
}

/// Evaluate one expression, resolving `$<id>` references to earlier results.
pub(crate) fn calculate(
    expression: &str,
    resolve: impl Fn(u64) -> Option<Rational>,
) -> Result<Rational, CalcError> {
    // Stop scanning at the first character past the cap; the rest is not read.
    if expression.chars().nth(MAX_EXPRESSION_CHARS).is_some() {
        return Err(CalcError::ExpressionTooLong);
    }
    let mut parser = Parser {
        input: expression.as_bytes(),
        position: 0,
        nodes: 0,
        depth: 0,
        resolve,
    };
    parser.parse()
}

/// `+ -` bind loosest, then `* /`, then unary sign, then `^`.
/// Unary minus therefore applies outside a power (`-2^2 = -4`) while an
/// exponent may carry its own sign (`2^-1 = 1/2`). `^` is right-associative.
struct Parser<'a, R> {
    input: &'a [u8],
    position: usize,
    nodes: usize,
    depth: usize,
    resolve: R,
}

impl<R: Fn(u64) -> Option<Rational>> Parser<'_, R> {
    fn parse(&mut self) -> Result<Rational, CalcError> {
        let value = self.expression()?;
        self.skip_space();
        if self.position != self.input.len() {
            return Err(CalcError::Syntax);
        }
        Ok(value)
    }

    fn expression(&mut self) -> Result<Rational, CalcError> {
        let mut value = self.term()?;
        loop {
            self.skip_space();
            let operator = match self.peek() {
                Some(operator @ (b'+' | b'-')) => operator,
                _ => break,
            };
            self.position += 1;
            self.node()?;
            let right = self.term()?;
            value = if operator == b'+' {
                value.add(&right)?
            } else {
                value.sub(&right)?
            };
        }
        Ok(value)
    }

    fn term(&mut self) -> Result<Rational, CalcError> {
        let mut value = self.unary()?;
        loop {
            self.skip_space();
            let operator = match self.peek() {
                Some(operator @ (b'*' | b'/')) => operator,
                _ => break,
            };
            self.position += 1;
            self.node()?;
            let right = self.unary()?;
            value = if operator == b'*' {
                value.mul(&right)?
            } else {
                value.div(&right)?
            };
        }
        Ok(value)
    }

    fn unary(&mut self) -> Result<Rational, CalcError> {
        self.skip_space();
        match self.peek() {
            Some(sign @ (b'-' | b'+')) => {
                self.position += 1;
                self.node()?;
                let value = self.nest(|parser| parser.unary())?;
                Ok(if sign == b'-' { value.neg() } else { value })
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<Rational, CalcError> {
        let base = self.primary()?;
        self.skip_space();
        if self.peek() != Some(b'^') {
            return Ok(base);
        }
        self.position += 1;
        self.node()?;
        // The exponent is a unary expression, which keeps `^` right-associative.
        let exponent = self.nest(|parser| parser.unary())?;
        power(&base, &exponent)
    }

    fn primary(&mut self) -> Result<Rational, CalcError> {
        self.skip_space();
        match self.peek() {
            Some(b'(') => {
                self.position += 1;
                let value = self.nest(|parser| parser.expression())?;
                self.skip_space();
                if self.peek() != Some(b')') {
                    return Err(CalcError::Syntax);
                }
                self.position += 1;
                self.node()?;
                Ok(value)
            }
            Some(b'$') => {
                self.position += 1;
                let id = self.reference_id()?;
                self.node()?;
                (self.resolve)(id).ok_or(CalcError::MissingValue(id))
            }
            Some(b'0'..=b'9') => {
                self.node()?;
                self.number()
            }
            Some(b'a'..=b'z') => {
                self.node()?;
                self.function()
            }
            _ => Err(CalcError::Syntax),
        }
    }

    /// Decimal digits with an optional exact fractional part: `1.25 = 5/4`.
    fn number(&mut self) -> Result<Rational, CalcError> {
        let mut integer = BigUint::zero();
        while let Some(digit @ b'0'..=b'9') = self.peek() {
            integer = integer.mul_add_small(10, u32::from(digit - b'0'));
            self.position += 1;
        }
        if self.peek() != Some(b'.') {
            return Rational::from_parts(false, integer, BigUint::from_u64(1));
        }
        self.position += 1;
        let mut fraction = BigUint::zero();
        let mut scale = BigUint::from_u64(1);
        let mut digits = 0;
        while let Some(digit @ b'0'..=b'9') = self.peek() {
            fraction = fraction.mul_add_small(10, u32::from(digit - b'0'));
            scale = scale.mul_add_small(10, 0);
            digits += 1;
            self.position += 1;
        }
        if digits == 0 {
            return Err(CalcError::Syntax);
        }
        Rational::from_parts(false, integer.mul(&scale).add(&fraction), scale)
    }

    fn reference_id(&mut self) -> Result<u64, CalcError> {
        let start = self.position;
        let mut value = 0u64;
        while let Some(digit @ b'0'..=b'9') = self.peek() {
            value = value
                .checked_mul(10)
                .and_then(|value| value.checked_add(u64::from(digit - b'0')))
                .ok_or(CalcError::Syntax)?;
            self.position += 1;
        }
        if self.position == start {
            return Err(CalcError::Syntax);
        }
        Ok(value)
    }

    fn function(&mut self) -> Result<Rational, CalcError> {
        let input = self.input;
        let start = self.position;
        while self.peek().is_some_and(|byte| byte.is_ascii_alphabetic()) {
            self.position += 1;
        }
        let name = &input[start..self.position];
        self.skip_space();
        if self.peek() != Some(b'(') {
            return Err(CalcError::Syntax);
        }
        self.position += 1;
        let first = self.nest(|parser| parser.expression())?;
        self.skip_space();
        if self.peek() != Some(b',') {
            return Err(CalcError::Syntax);
        }
        self.position += 1;
        let second = self.nest(|parser| parser.expression())?;
        self.skip_space();
        if self.peek() != Some(b')') {
            return Err(CalcError::Syntax);
        }
        self.position += 1;
        match name {
            b"gcd" => gcd_of(&first, &second),
            b"lcm" => lcm_of(&first, &second),
            b"comb" => combinatorics(&first, &second, Kind::Combination),
            b"perm" => combinatorics(&first, &second, Kind::Permutation),
            _ => Err(CalcError::Syntax),
        }
    }

    /// Enter one nesting construct: parentheses, a function argument, an
    /// exponent or a unary sign. Capping the count bounds the parser's stack.
    fn nest<T>(
        &mut self,
        work: impl FnOnce(&mut Self) -> Result<T, CalcError>,
    ) -> Result<T, CalcError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(CalcError::TooDeep);
        }
        let value = work(self)?;
        self.depth -= 1;
        Ok(value)
    }

    fn node(&mut self) -> Result<(), CalcError> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(CalcError::TooManyNodes);
        }
        Ok(())
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.position).copied()
    }

    fn skip_space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.position += 1;
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Combination,
    Permutation,
}

/// A run of decimal digits, refused before it can pass the bit cap.
fn decimal(text: &str) -> Option<BigUint> {
    if text.is_empty() {
        return None;
    }
    let mut value = BigUint::zero();
    for byte in text.bytes() {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.mul_add_small(10, u32::from(byte - b'0'));
        if value.bit_len() > MAX_BITS {
            return None;
        }
    }
    Some(value)
}

fn gcd_of(left: &Rational, right: &Rational) -> Result<Rational, CalcError> {
    Rational::from_parts(
        false,
        gcd(left.numerator.clone(), right.numerator.clone()),
        lcm(left.denominator.clone(), right.denominator.clone()),
    )
}

fn lcm_of(left: &Rational, right: &Rational) -> Result<Rational, CalcError> {
    Rational::from_parts(
        false,
        lcm(left.numerator.clone(), right.numerator.clone()),
        gcd(left.denominator.clone(), right.denominator.clone()),
    )
}

/// `comb(n, k)` and `perm(n, k)` for non-negative integer operands.
fn combinatorics(n: &Rational, k: &Rational, kind: Kind) -> Result<Rational, CalcError> {
    let one = BigUint::from_u64(1);
    if n.denominator != one || k.denominator != one || n.negative || k.negative {
        return Err(CalcError::InvalidArgument);
    }
    let (n, k) = (&n.numerator, &k.numerator);
    if k > n {
        return Ok(Rational::zero());
    }
    // Count the shorter side: comb(n, k) = comb(n, n - k), so a huge k near n stays cheap.
    let steps = match kind {
        Kind::Combination => {
            let complement = n.sub(k);
            if *k < complement {
                k.clone()
            } else {
                complement
            }
        }
        Kind::Permutation => k.clone(),
    };
    // Every factor is below n, so the result has at most `steps * bit_len(n)` bits.
    if steps.bit_len() > 13 {
        return Err(CalcError::CostExceeded);
    }
    let steps = to_u64(&steps).ok_or(CalcError::CostExceeded)?;
    if steps * n.bit_len() > MAX_BITS {
        return Err(CalcError::CostExceeded);
    }
    let base = n.sub(&BigUint::from_u64(steps));
    let mut accumulator = BigUint::from_u64(1);
    for step in 1..=steps {
        accumulator = accumulator.mul(&base.add(&BigUint::from_u64(step)));
        if accumulator.bit_len() > MAX_BITS {
            return Err(CalcError::Overflow);
        }
        if let Kind::Combination = kind {
            let (quotient, remainder) = accumulator.div_rem_small(step as u32);
            debug_assert_eq!(remainder, 0);
            accumulator = quotient;
        }
    }
    Rational::from_parts(false, accumulator, BigUint::from_u64(1))
}

fn power(base: &Rational, exponent: &Rational) -> Result<Rational, CalcError> {
    if exponent.denominator != BigUint::from_u64(1) {
        return Err(CalcError::FractionalExponent);
    }
    let negative_exponent = exponent.negative;
    if base.numerator.is_zero() {
        if negative_exponent {
            return Err(CalcError::DivisionByZero);
        }
        return Ok(if exponent.numerator.is_zero() {
            Rational::one()
        } else {
            Rational::zero()
        });
    }
    let one = BigUint::from_u64(1);
    if base.numerator == one && base.denominator == one {
        // Unit magnitude needs no exponent conversion, even for an enormous one.
        // A proper fraction such as 1/2 is not unit magnitude and must be raised.
        let negative = base.negative && exponent.numerator.is_odd();
        return Rational::from_parts(negative, one.clone(), one);
    }
    let magnitude = to_u64(&exponent.numerator).ok_or(CalcError::CostExceeded)?;
    // `bits^(magnitude)` has at least `(bits - 1) * magnitude + 1` bits, so this
    // rejects an oversized result before any multiplication happens.
    for bits in [base.numerator.bit_len(), base.denominator.bit_len()] {
        let estimate = if bits == 0 {
            0
        } else {
            (bits - 1)
                .checked_mul(magnitude)
                .and_then(|estimate| estimate.checked_add(1))
                .ok_or(CalcError::CostExceeded)?
        };
        if estimate > MAX_BITS {
            return Err(CalcError::CostExceeded);
        }
    }
    let numerator = pow_magnitude(&base.numerator, magnitude)?;
    let denominator = pow_magnitude(&base.denominator, magnitude)?;
    let negative = base.negative && exponent.numerator.is_odd();
    if negative_exponent {
        Rational::from_parts(negative, denominator, numerator)
    } else {
        Rational::from_parts(negative, numerator, denominator)
    }
}

/// Exponentiation by squaring; every intermediate stays under the cap.
fn pow_magnitude(base: &BigUint, mut exponent: u64) -> Result<BigUint, CalcError> {
    let mut result = BigUint::from_u64(1);
    let mut square = base.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result.mul(&square);
            if result.bit_len() > MAX_BITS {
                return Err(CalcError::Overflow);
            }
        }
        exponent >>= 1;
        if exponent > 0 {
            square = square.mul(&square);
            if square.bit_len() > MAX_BITS {
                return Err(CalcError::Overflow);
            }
        }
    }
    Ok(result)
}

fn gcd(mut left: BigUint, mut right: BigUint) -> BigUint {
    if left.is_zero() {
        return right;
    }
    if right.is_zero() {
        return left;
    }
    let shift = left.trailing_zeros().min(right.trailing_zeros());
    left = left.shr(left.trailing_zeros());
    right = right.shr(right.trailing_zeros());
    while !left.is_zero() {
        if left > right {
            std::mem::swap(&mut left, &mut right);
        }
        right = right.sub(&left);
        if right.is_zero() {
            break;
        }
        right = right.shr(right.trailing_zeros());
    }
    left.shl(shift)
}

fn lcm(left: BigUint, right: BigUint) -> BigUint {
    if left.is_zero() || right.is_zero() {
        return BigUint::zero();
    }
    let divisor = gcd(left.clone(), right.clone());
    left.mul(&right).div_rem(&divisor).0
}

fn to_u64(value: &BigUint) -> Option<u64> {
    match value.limbs.len() {
        0 => Some(0),
        1 => Some(u64::from(value.limbs[0])),
        2 => Some((u64::from(value.limbs[1]) << 32) | u64::from(value.limbs[0])),
        _ => None,
    }
}

/// Little-endian base-2^32 magnitude with no trailing zero limbs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u32>,
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len().cmp(&other.limbs.len());
        }
        for index in (0..self.limbs.len()).rev() {
            match self.limbs[index].cmp(&other.limbs[index]) {
                Ordering::Equal => continue,
                order => return order,
            }
        }
        Ordering::Equal
    }
}

impl BigUint {
    fn zero() -> Self {
        Self::default()
    }

    fn from_u64(value: u64) -> Self {
        let mut limbs = Vec::new();
        if value != 0 {
            limbs.push(value as u32);
            let high = (value >> 32) as u32;
            if high != 0 {
                limbs.push(high);
            }
        }
        Self { limbs }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn is_odd(&self) -> bool {
        self.limbs.first().is_some_and(|limb| limb & 1 == 1)
    }

    fn bit_len(&self) -> u64 {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() as u64 - 1) * 32 + u64::from(32 - top.leading_zeros()),
        }
    }

    fn bit(&self, index: u64) -> bool {
        let limb = (index / 32) as usize;
        self.limbs
            .get(limb)
            .is_some_and(|&limb| (limb >> (index % 32)) & 1 == 1)
    }

    fn trailing_zeros(&self) -> u64 {
        for (index, &limb) in self.limbs.iter().enumerate() {
            if limb != 0 {
                return index as u64 * 32 + u64::from(limb.trailing_zeros());
            }
        }
        0
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut limbs = Vec::with_capacity(len + 1);
        let mut carry = 0u64;
        for index in 0..len {
            let left = u64::from(self.limbs.get(index).copied().unwrap_or(0));
            let right = u64::from(other.limbs.get(index).copied().unwrap_or(0));
            let sum = left + right + carry;
            limbs.push(sum as u32);
            carry = sum >> 32;
        }
        if carry != 0 {
            limbs.push(carry as u32);
        }
        Self { limbs }
    }

    /// Requires `self >= other`.
    fn sub(&self, other: &Self) -> Self {
        debug_assert!(self >= other);
        let mut limbs = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for (index, &limb) in self.limbs.iter().enumerate() {
            let right = i64::from(other.limbs.get(index).copied().unwrap_or(0));
            let mut difference = i64::from(limb) - right - borrow;
            if difference < 0 {
                difference += 1 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            limbs.push(difference as u32);
        }
        let mut value = Self { limbs };
        value.trim();
        value
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut limbs = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (left_index, &left) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (right_index, &right) in other.limbs.iter().enumerate() {
                let index = left_index + right_index;
                let product = u64::from(limbs[index]) + u64::from(left) * u64::from(right) + carry;
                limbs[index] = product as u32;
                carry = product >> 32;
            }
            let mut index = left_index + other.limbs.len();
            while carry != 0 && index < limbs.len() {
                let product = u64::from(limbs[index]) + carry;
                limbs[index] = product as u32;
                carry = product >> 32;
                index += 1;
            }
            debug_assert_eq!(carry, 0, "product must fit its allocated limbs");
        }
        let mut value = Self { limbs };
        value.trim();
        value
    }

    /// `self * factor + addend` for a single small multiplier.
    fn mul_add_small(&self, factor: u32, addend: u32) -> Self {
        let mut limbs = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = u64::from(addend);
        for &limb in &self.limbs {
            let product = u64::from(limb) * u64::from(factor) + carry;
            limbs.push(product as u32);
            carry = product >> 32;
        }
        if carry != 0 {
            limbs.push(carry as u32);
        }
        let mut value = Self { limbs };
        value.trim();
        value
    }

    fn div_rem_small(&self, divisor: u32) -> (Self, u32) {
        debug_assert!(divisor != 0);
        let mut limbs = vec![0u32; self.limbs.len()];
        let mut remainder = 0u64;
        for index in (0..self.limbs.len()).rev() {
            let current = (remainder << 32) | u64::from(self.limbs[index]);
            limbs[index] = (current / u64::from(divisor)) as u32;
            remainder = current % u64::from(divisor);
        }
        let mut quotient = Self { limbs };
        quotient.trim();
        (quotient, remainder as u32)
    }

    fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        debug_assert!(!divisor.is_zero());
        if self < divisor {
            return (Self::zero(), self.clone());
        }
        let mut quotient = Self {
            limbs: vec![0u32; self.limbs.len()],
        };
        let mut remainder = Self::zero();
        for index in (0..self.bit_len()).rev() {
            remainder = remainder.shl(1);
            if self.bit(index) {
                if remainder.limbs.is_empty() {
                    remainder.limbs.push(1);
                } else {
                    remainder.limbs[0] |= 1;
                }
            }
            if remainder >= *divisor {
                remainder = remainder.sub(divisor);
                quotient.limbs[(index / 32) as usize] |= 1 << (index % 32);
            }
        }
        quotient.trim();
        (quotient, remainder)
    }

    fn shl(&self, bits: u64) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let mut limbs = vec![0u32; (bits / 32) as usize];
        let shift = (bits % 32) as u32;
        if shift == 0 {
            limbs.extend_from_slice(&self.limbs);
            return Self { limbs };
        }
        let mut carry = 0u32;
        for &limb in &self.limbs {
            limbs.push((limb << shift) | carry);
            carry = limb >> (32 - shift);
        }
        if carry != 0 {
            limbs.push(carry);
        }
        Self { limbs }
    }

    fn shr(&self, bits: u64) -> Self {
        let skip = (bits / 32) as usize;
        if skip >= self.limbs.len() {
            return Self::zero();
        }
        let source = &self.limbs[skip..];
        let shift = (bits % 32) as u32;
        let mut limbs = Vec::with_capacity(source.len());
        if shift == 0 {
            limbs.extend_from_slice(source);
        } else {
            for (index, &limb) in source.iter().enumerate() {
                let high = source.get(index + 1).copied().unwrap_or(0);
                limbs.push((limb >> shift) | (high << (32 - shift)));
            }
        }
        let mut value = Self { limbs };
        value.trim();
        value
    }

    fn to_decimal(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        const CHUNK: u32 = 1_000_000_000;
        let mut chunks = Vec::new();
        let mut rest = self.clone();
        while !rest.is_zero() {
            let (quotient, remainder) = rest.div_rem_small(CHUNK);
            chunks.push(remainder);
            rest = quotient;
        }
        let mut text = chunks.last().copied().unwrap_or(0).to_string();
        for chunk in chunks.iter().rev().skip(1) {
            text.push_str(&format!("{chunk:09}"));
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(expression: &str) -> Result<Rational, CalcError> {
        calculate(expression, |_| None)
    }

    fn value(expression: &str) -> String {
        eval(expression).unwrap().to_string()
    }

    fn error(expression: &str) -> CalcError {
        eval(expression).unwrap_err()
    }

    #[test]
    fn precedence_associativity_and_unary() {
        assert_eq!(value("1+2*3"), "7");
        assert_eq!(value("(1+2)*3"), "9");
        assert_eq!(value("7-2-3"), "2");
        assert_eq!(value(" 1 +\t2 "), "3");
        // Unary minus binds outside a power; an exponent carries its own sign.
        assert_eq!(value("-2^2"), "-4");
        assert_eq!(value("(-2)^2"), "4");
        assert_eq!(value("(-2)^3"), "-8");
        assert_eq!(value("2^3^2"), "512");
        assert_eq!(value("2^-1"), "1/2");
        assert_eq!(value("2^-2"), "1/4");
        assert_eq!(value("--3"), "3");
        // Only a true unit magnitude may skip the exponent; 1/2 must be raised.
        assert_eq!(value("(1/2)^3"), "1/8");
        assert_eq!(value("(1/2)^-3"), "8");
        assert_eq!(value("(-1/2)^3"), "-1/8");
        assert_eq!(value("(3/2)^2"), "9/4");
        assert_eq!(value("(2/3)^-2"), "9/4");
        assert_eq!(value("(-1)^1000001"), "-1");
    }

    #[test]
    fn exact_rationals_normalize() {
        assert_eq!(value("10/4"), "5/2");
        assert_eq!(value("4/2"), "2");
        assert_eq!(value("-6/4"), "-3/2");
        assert_eq!(value("1/3+1/6"), "1/2");
        assert_eq!(value("0/5"), "0");
        assert_eq!(value("0.5"), "1/2");
        assert_eq!(value("1.25+0.75"), "2");
        assert_eq!(value("(1/3)*3"), "1");
        assert_eq!(value("2^100"), "1267650600228229401496703205376");
    }

    #[test]
    fn contract_example_batch() {
        // comb(20,3) = 1140, then 1140/4 = 285 through the resolver.
        let comb = eval("comb(20,3)").unwrap();
        assert_eq!(comb.to_string(), "1140");
        let resolved = |id: u64| (id == 0).then(|| comb.clone());
        assert_eq!(calculate("$0/4", resolved).unwrap().to_string(), "285");
        // Each reference is resolved on its own; a missing one fails only its item.
        let two_ids = |id: u64| match id {
            0 => Some(comb.clone()),
            1 => Some(eval("3/4").unwrap()),
            _ => None,
        };
        assert_eq!(calculate("$0+$1", two_ids).unwrap().to_string(), "4563/4");
        assert_eq!(
            calculate("$0+$2", two_ids).unwrap_err(),
            CalcError::MissingValue(2)
        );
    }

    #[test]
    fn division_by_zero_and_missing_value_are_local() {
        assert_eq!(error("1/0"), CalcError::DivisionByZero);
        assert_eq!(error("0^-1"), CalcError::DivisionByZero);
        assert_eq!(error("2/(3-3)"), CalcError::DivisionByZero);
        // A dependent item reports the ID it could not read, never a wrong value.
        assert_eq!(error("$7+1"), CalcError::MissingValue(7));
        let failed = |_| None;
        assert_eq!(
            calculate("$2*3", failed).unwrap_err(),
            CalcError::MissingValue(2)
        );
    }

    #[test]
    fn functions() {
        assert_eq!(value("gcd(12,8)"), "4");
        assert_eq!(value("lcm(4,6)"), "12");
        assert_eq!(value("gcd(1/2,1/3)"), "1/6");
        assert_eq!(value("lcm(1/2,1/3)"), "1");
        assert_eq!(value("gcd(0,9)"), "9");
        assert_eq!(value("perm(5,2)"), "20");
        assert_eq!(value("comb(5,7)"), "0");
        assert_eq!(value("comb(30,15)"), "155117520");
        assert_eq!(error("comb(1/2,1)"), CalcError::InvalidArgument);
        assert_eq!(error("comb(-1,2)"), CalcError::InvalidArgument);
        assert_eq!(error("perm(2,1/2)"), CalcError::InvalidArgument);
        assert_eq!(error("sqrt(4,1)"), CalcError::Syntax);
    }

    #[test]
    fn caps_are_enforced_before_the_work() {
        assert_eq!(
            error(&"1".repeat(MAX_EXPRESSION_CHARS + 1)),
            CalcError::ExpressionTooLong
        );
        // 129 literals and 128 operators: 257 nodes.
        let nodes = vec!["1"; 129].join("+");
        assert_eq!(error(&nodes), CalcError::TooManyNodes);
        assert_eq!(value(&vec!["1"; 128].join("+")), "128");
        let nested = format!("{}1{}", "(".repeat(MAX_DEPTH), ")".repeat(MAX_DEPTH));
        assert_eq!(value(&nested), "1");
        let too_nested = format!(
            "{}1{}",
            "(".repeat(MAX_DEPTH + 1),
            ")".repeat(MAX_DEPTH + 1)
        );
        assert_eq!(error(&too_nested), CalcError::TooDeep);
        // A function argument nests one level, like a parenthesized group.
        assert_eq!(value("gcd((1),2)"), "1");
        // Exponent and unary chains recurse, so they draw on the same budget.
        let exponents = format!("{}1", "1^".repeat(MAX_DEPTH));
        assert_eq!(value(&exponents), "1");
        assert_eq!(
            error(&format!("{}1", "1^".repeat(MAX_DEPTH + 1))),
            CalcError::TooDeep
        );
        let signs = format!("{}1", "-".repeat(MAX_DEPTH));
        assert_eq!(value(&signs), "1");
        assert_eq!(
            error(&format!("{}1", "-".repeat(MAX_DEPTH + 1))),
            CalcError::TooDeep
        );
        // Cost is estimated from bit lengths, not discovered by multiplying.
        assert_eq!(error("2^5000"), CalcError::CostExceeded);
        assert_eq!(error("2^4096"), CalcError::CostExceeded);
        assert!(eval("2^4095").is_ok());
        assert_eq!(error("2^(1/2)"), CalcError::FractionalExponent);
        assert_eq!(error("2^(10^30)"), CalcError::CostExceeded);
        assert_eq!(error("comb(10^9,1000)"), CalcError::CostExceeded);
        // The shorter side of the symmetry keeps a huge near-n operand cheap.
        assert_eq!(value("comb(10^9,10^9-1)"), "1000000000");
        // A unit magnitude never needs the exponent converted or multiplied.
        assert_eq!(value("1^99999999999999999999999999"), "1");
        assert_eq!(value("(-1)^99999999999999999999999999"), "-1");
    }

    #[test]
    fn bit_cap_applies_to_computed_values() {
        let large = eval("2^3000").unwrap();
        let resolved = |_| Some(large.clone());
        assert_eq!(
            calculate("$0*$0", resolved).unwrap_err(),
            CalcError::Overflow
        );
        assert!(calculate("$0/3", resolved).is_ok());
    }

    #[test]
    fn the_canonical_form_round_trips_and_nothing_else_parses() {
        for text in ["0", "7", "-3", "5/2", "-1/3", "1140", "285"] {
            let value = Rational::from_canonical(text).expect(text);
            assert_eq!(value.to_string(), text);
        }
        // A wide exact value survives, because the canonical form is decimal.
        let wide = eval("2^4095").unwrap();
        let text = wide.to_string();
        assert_eq!(Rational::from_canonical(&text), Some(wide));
        // Anything `Display` would not emit, or a normalized value, is refused.
        for text in [
            "", "+", " 1", "1 ", "+1", "01", "4/2", "1/0", "-0", "1.5", "",
        ] {
            assert_eq!(Rational::from_canonical(text), None, "{text:?}");
        }
        // A value past the bit cap is refused while parsing, not after.
        let too_wide = format!("1{}", "0".repeat(2000));
        assert_eq!(Rational::from_canonical(&too_wide), None);
        // The recovered value equals the original, including nonterminating
        // fractions and values near the cap, not merely its text.
        for expression in ["1/3", "-7/11", "comb(30,15)", "(2^4000)/3", "0"] {
            let original = eval(expression).unwrap();
            assert_eq!(
                Rational::from_canonical(&original.to_string()),
                Some(original),
                "{expression}"
            );
        }
    }
}
