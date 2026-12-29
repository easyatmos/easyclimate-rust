use super::precision::round_input;

pub(super) fn full_pressure(
    pressure: f64,
    base_pressure: Option<f64>,
    factor: Option<f64>,
    single_precision: [bool; 2],
) -> f64 {
    let [sum_f32, scale_f32] = single_precision;
    let pressure = base_pressure.map_or(pressure, |base| round_input(pressure + base, sum_f32));
    match factor {
        Some(factor) if scale_f32 => f64::from(pressure as f32 * factor as f32),
        Some(factor) => pressure * factor,
        None => pressure,
    }
}
