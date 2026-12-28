#[track_caller]
pub fn assert_f64_roundoff(actual: f64, expected_bits: u64, scale_floor: f64) {
    let expected = f64::from_bits(expected_bits);
    let tolerance = 4.0 * f64::EPSILON * expected.abs().max(scale_floor);
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual:.17e}, expected {expected:.17e}, tolerance {tolerance:.3e}"
    );
}

#[allow(dead_code)]
#[track_caller]
pub fn assert_f32_roundoff(actual: f32, expected_bits: u32, scale_floor: f32) {
    let expected = f32::from_bits(expected_bits);
    let tolerance = 4.0 * f32::EPSILON * expected.abs().max(scale_floor);
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual:.9e}, expected {expected:.9e}, tolerance {tolerance:.3e}"
    );
}

#[allow(dead_code)]
#[track_caller]
pub fn assert_f64_array_roundoff<const N: usize>(
    actual: [f64; N],
    expected_bits: [u64; N],
    scale_floor: f64,
) {
    for (value, bits) in actual.into_iter().zip(expected_bits) {
        assert_f64_roundoff(value, bits, scale_floor);
    }
}
