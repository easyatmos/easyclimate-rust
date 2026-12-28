use super::air_temperature::pressure_and_kelvin_from_state;
use super::equivalent_potential_temperature::{
    TemperatureUnit, convert_temperature_f32, convert_temperature_f64,
    equivalent_potential_temperature,
};
use super::precision::round_input;
use super::psadiabatic::{AdiabaticTable, MissingTemperature};

pub(super) fn wet_bulb_from_state(
    table: &AdiabaticTable,
    [theta, pressure, base_pressure, vapor]: [f64; 4],
    [theta_f32, pressure_f32, conversion_f32]: [bool; 3],
    unit: TemperatureUnit,
) -> Result<f64, MissingTemperature> {
    let (pressure, temperature) =
        pressure_and_kelvin_from_state([theta, pressure, base_pressure], theta_f32, pressure_f32);
    let kelvin = wet_bulb_temperature(table, pressure, temperature, vapor)?;
    let kelvin = round_input(kelvin, pressure_f32);
    Ok(if conversion_f32 {
        f64::from(convert_temperature_f32(kelvin as f32, unit))
    } else {
        convert_temperature_f64(kelvin, unit)
    })
}

pub(super) fn wet_bulb_temperature(
    table: &AdiabaticTable,
    pressure: f64,
    temperature: f64,
    vapor: f64,
) -> Result<f64, MissingTemperature> {
    if pressure.is_nan() || temperature.is_nan() || vapor.is_nan() {
        return Ok(f64::NAN);
    }
    let theta_e = equivalent_potential_temperature(vapor, temperature, pressure);
    table.temperature(theta_e, pressure / 100.0)
}
