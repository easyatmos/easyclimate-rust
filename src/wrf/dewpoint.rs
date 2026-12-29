use super::equivalent_potential_temperature::{TemperatureUnit, vapor_pressure};
use super::pressure::full_pressure;

pub(super) fn dewpoint_celsius(pressure_hpa: f64, vapor: f64) -> f64 {
    let log_pressure = vapor_pressure(vapor.max(0.0), pressure_hpa).max(0.001).ln();
    243.5_f64.mul_add(log_pressure, -440.8) / (19.48 - log_pressure)
}

pub(super) fn dewpoint_from_state(
    pressure_pa: f64,
    base_pressure: Option<f64>,
    vapor: f64,
    sum_f32: bool,
    unit: TemperatureUnit,
) -> f64 {
    // The legacy NetCDF path adds pressure fields in their native
    // precision, then masked-array scalar multiplication promotes to f64.
    let pressure_hpa = full_pressure(pressure_pa, base_pressure, Some(0.01), [sum_f32, false]);
    if pressure_hpa.is_nan() || vapor.is_nan() {
        return f64::NAN;
    }
    let celsius = dewpoint_celsius(pressure_hpa, vapor);
    match unit {
        TemperatureUnit::Celsius => celsius,
        TemperatureUnit::Kelvin => celsius + 273.15,
        TemperatureUnit::Fahrenheit => {
            let kelvin = celsius + 273.15_f64;
            1.8 * (kelvin - 273.15) + 32.0
        }
    }
}
