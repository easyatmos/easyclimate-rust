use super::equivalent_potential_temperature::virtual_temperature_kelvin;
use super::geopotential::{GRAVITY, geopotential};
use super::precision::round_input;
use super::pressure::full_pressure;
use super::temperature::temperature_kelvin;

const DRY_AIR_GAS_CONSTANT: f64 = 287.0;

pub(super) fn precipitable_water(
    [theta, p, pb, vapor]: [&[f64]; 4],
    [ph, phb]: [&[f64]; 2],
    [theta_f32, pressure_f32, geopotential_f32]: [bool; 3],
) -> f64 {
    let height =
        |level: usize| geopotential(&[ph[level], phb[level]], &[], geopotential_f32) / GRAVITY;
    let mut lower = height(0);
    let mut water = 0.0;
    for level in 0..theta.len() {
        let pressure = full_pressure(p[level], Some(pb[level]), None, [pressure_f32, false]);
        let theta = round_input(theta[level] + 300.0, theta_f32);
        let temperature = round_input(temperature_kelvin(pressure, theta), pressure_f32);
        let vapor = vapor[level];
        let virtual_temperature =
            round_input(virtual_temperature_kelvin(temperature, vapor), pressure_f32);
        let upper = height(level + 1);
        let density = pressure / (DRY_AIR_GAS_CONSTANT * virtual_temperature);
        water += (density * vapor) * (upper - lower);
        lower = upper;
    }
    water
}
