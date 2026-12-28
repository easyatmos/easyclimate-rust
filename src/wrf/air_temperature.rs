use super::equivalent_potential_temperature::{
    TemperatureUnit, convert_temperature_f32, convert_temperature_f64, virtual_temperature_kelvin,
};
use super::precision::round_input;
use super::temperature::temperature_kelvin;

const BASE_POTENTIAL_TEMPERATURE_K: f64 = 300.0;

fn full_theta(perturbation: f64, single_precision: bool) -> f64 {
    round_input(
        perturbation + BASE_POTENTIAL_TEMPERATURE_K,
        single_precision,
    )
}

pub(super) fn potential_temperature_from_perturbation(
    perturbation: f64,
    single_precision: bool,
    unit: TemperatureUnit,
) -> f64 {
    let kelvin = full_theta(perturbation, single_precision);
    if single_precision {
        f64::from(convert_temperature_f32(kelvin as f32, unit))
    } else {
        convert_temperature_f64(kelvin, unit)
    }
}

pub(super) fn temperature_from_state(
    state: [f64; 3],
    vapor: Option<f64>,
    [theta_f32, pressure_f32, conversion_f32]: [bool; 3],
    unit: TemperatureUnit,
) -> f64 {
    let (_, kelvin) = pressure_and_kelvin_from_state(state, theta_f32, pressure_f32);
    let kelvin = vapor.map_or(kelvin, |vapor| {
        round_input(virtual_temperature_kelvin(kelvin, vapor), pressure_f32)
    });
    if conversion_f32 {
        f64::from(convert_temperature_f32(kelvin as f32, unit))
    } else {
        convert_temperature_f64(kelvin, unit)
    }
}

pub(super) fn pressure_and_kelvin_from_state(
    [theta_perturbation, pressure_perturbation, base_pressure]: [f64; 3],
    theta_f32: bool,
    pressure_f32: bool,
) -> (f64, f64) {
    let pressure = round_input(pressure_perturbation + base_pressure, pressure_f32);
    let theta = full_theta(theta_perturbation, theta_f32);
    let kelvin = round_input(temperature_kelvin(pressure, theta), pressure_f32);
    (pressure, kelvin)
}
