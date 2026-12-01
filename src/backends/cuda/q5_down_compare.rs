// Focused no-device check of the comparator: exact rows, reported signed-zero
// and one-ulp differences, the caller's limit and the refusals.

#[test]
fn comparator_is_finite_exact_and_bounded() {
    let reference = [1.0_f32, 2.0, 0.0];
    assert_eq!(
        compare(&reference, &reference, RELATIVE_LIMIT)
            .map(|c| (c.differing_rows, c.differing_bits)),
        Ok((0, 0))
    );
    assert_eq!(
        compare(&[-0.0], &[0.0], RELATIVE_LIMIT).map(|c| (
            c.differing_rows,
            c.differing_bits,
            c.max_relative
        )),
        Ok((1, 1, 0.0)),
        "opposite zero is a reported bit difference, not an exact row"
    );
    let ulp = [f32::from_bits(1.0_f32.to_bits() + 1), 2.0, 0.0];
    let comparison = compare(&ulp, &reference, RELATIVE_LIMIT).unwrap();
    assert_eq!(
        (comparison.differing_rows, comparison.differing_bits),
        (1, 1)
    );
    assert!(comparison.max_relative < RELATIVE_LIMIT);
    assert!(compare(&[1.0, 2.0 + 1e-4, 0.0], &reference, RELATIVE_LIMIT).is_err());
    assert!(
        compare(&[1.0, 2.0, 1e-30], &reference, RELATIVE_LIMIT).is_err(),
        "zero reference"
    );
    assert!(
        compare(&[f32::NAN], &[f32::NAN], RELATIVE_LIMIT).is_err(),
        "identical NaNs"
    );
    assert!(
        compare(&[1.0], &reference, RELATIVE_LIMIT).is_err(),
        "length mismatch"
    );
    // The limit is the caller's: the same pair passes the wider one only.
    assert!(compare(&[1.0, 2.0 + 1e-5, 0.0], &reference, RELATIVE_LIMIT).is_err());
    assert!(compare(&[1.0, 2.0 + 1e-5, 0.0], &reference, EFFECT_LIMIT).is_ok());
}
