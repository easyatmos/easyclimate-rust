use super::precision::round_input;
use super::temperature::temperature_kelvin;

pub(super) fn relative_humidity_percent(vapor: f64, pressure: f64, kelvin: f64) -> f64 {
    const EPSILON: f64 = 0.622;
    let saturation_pressure = 6.112 * (17.67 * (kelvin - 273.15) / (kelvin - 29.65)).exp();
    let denominator = pressure.mul_add(0.01, -(1.0 - EPSILON) * saturation_pressure);
    let saturation_vapor = EPSILON * saturation_pressure / denominator;
    // Fortran's MIN returns the numeric operand when the ratio is NaN.
    let upper_bounded = (vapor / saturation_vapor).min(1.0);
    100.0 * upper_bounded.max(0.0)
}

pub(super) fn relative_humidity_from_state(
    [vapor, p, pb, theta]: [f64; 4],
    [pressure_f32, theta_f32]: [bool; 2],
) -> f64 {
    let pressure = round_input(p + pb, pressure_f32);
    let theta = round_input(theta + 300.0, theta_f32);
    let kelvin = round_input(temperature_kelvin(pressure, theta), pressure_f32);
    relative_humidity_from_temperature([vapor, pressure, kelvin])
}

pub(super) fn relative_humidity_from_temperature([vapor, pressure, kelvin]: [f64; 3]) -> f64 {
    if vapor.is_nan() || pressure.is_nan() || kelvin.is_nan() {
        return f64::NAN;
    }
    relative_humidity_percent(vapor.max(0.0), pressure, kelvin)
}
