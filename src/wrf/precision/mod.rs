/// Reproduce a single-precision evaluation step before continuing in f64.
pub(super) fn round_input(value: f64, single_precision: bool) -> f64 {
    if single_precision {
        f64::from(value as f32)
    } else {
        value
    }
}
