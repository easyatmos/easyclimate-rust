pub(super) fn half_sum(left: f64, right: f64) -> f64 {
    half::f16::from_f64(left + right).to_f64()
}

pub(super) fn paired_half_sum([lower, lower_base, upper, upper_base]: [f64; 4]) -> f64 {
    half_sum(half_sum(lower, lower_base), half_sum(upper, upper_base))
}

pub(super) fn paired_integer_sum([lower, lower_base, upper, upper_base]: [i64; 4]) -> i64 {
    lower
        .wrapping_add(lower_base)
        .wrapping_add(upper.wrapping_add(upper_base))
}

pub(super) fn half_field(values: &[f64], factor: Option<f64>, round_scale: bool) -> f64 {
    match *values {
        [value] => factor.map_or(value, |scale| {
            if round_scale {
                value * half::f16::from_f64(scale).to_f64()
            } else {
                value * scale
            }
        }),
        [left, right] => {
            let sum = half_sum(left, right);
            factor.map_or(sum, |scale| sum * scale)
        }
        [a, b, c, d] => paired_half_sum([a, b, c, d]),
        _ => unreachable!("expected one, two, or four half-precision fields"),
    }
}
