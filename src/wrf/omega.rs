use super::equivalent_potential_temperature::virtual_temperature_kelvin;
use super::geopotential::GRAVITY;
use super::precision::round_input;
use super::temperature::temperature_kelvin;

const DRY_AIR_GAS_CONSTANT: f64 = 287.0;

pub(super) fn omega_from_state(state: [f64; 6], single_precision: [bool; 3]) -> f64 {
    let [theta_perturbation, p, pb, vapor, w_lower, w_upper] = state;
    let [theta_f32, pressure_f32, wind_f32] = single_precision;
    let pressure = round_input(p + pb, pressure_f32);
    let theta = round_input(theta_perturbation + 300.0, theta_f32);
    let temperature = round_input(temperature_kelvin(pressure, theta), pressure_f32);
    let wind = round_input(w_lower + w_upper, wind_f32) * 0.5;
    let virtual_temperature = virtual_temperature_kelvin(temperature, vapor);
    (-GRAVITY * pressure) / (DRY_AIR_GAS_CONSTANT * virtual_temperature) * wind
}
