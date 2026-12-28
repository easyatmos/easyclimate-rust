use super::precision::round_input;
use super::temperature::{DRY_AIR_EXPONENT, temperature_kelvin};

const MIN_VAPOR: f64 = 1e-15;
pub(super) const VAPOR_TO_DRY_AIR_MASS_RATIO: f64 = 0.622;
const MOIST_EXPONENT_CORRECTION: f64 = 0.608 - 0.887;

#[derive(Clone, Copy)]
pub(super) enum TemperatureUnit {
    Kelvin,
    Celsius,
    Fahrenheit,
}

#[derive(Clone, Copy)]
pub(super) struct EthPrecision {
    pub theta_f32: bool,
    pub pressure_f32: bool,
    pub vapor_f32: bool,
}

pub(super) fn equivalent_potential_temperature_from_state(
    [
        theta_perturbation,
        pressure_perturbation,
        base_pressure,
        vapor,
    ]: [f64; 4],
    precision: EthPrecision,
    unit: TemperatureUnit,
) -> f64 {
    let theta = round_input(theta_perturbation + 300.0, precision.theta_f32);
    let pressure = round_input(
        pressure_perturbation + base_pressure,
        precision.pressure_f32,
    );
    let temperature = round_input(temperature_kelvin(pressure, theta), precision.pressure_f32);
    let theta_e = equivalent_potential_temperature(vapor, temperature, pressure);
    if precision.vapor_f32 {
        f64::from(convert_temperature_f32(theta_e as f32, unit))
    } else {
        convert_temperature_f64(theta_e, unit)
    }
}

pub(super) fn virtual_temperature_kelvin(temperature: f64, vapor: f64) -> f64 {
    let epsilon = VAPOR_TO_DRY_AIR_MASS_RATIO;
    temperature * (epsilon + vapor) / (epsilon * (1.0 + vapor))
}

pub(super) fn convert_temperature_f32(kelvin: f32, unit: TemperatureUnit) -> f32 {
    match unit {
        TemperatureUnit::Kelvin => kelvin,
        TemperatureUnit::Celsius => kelvin - 273.15,
        TemperatureUnit::Fahrenheit => 1.8 * (kelvin - 273.15) + 32.0,
    }
}

pub(super) fn convert_temperature_f64(kelvin: f64, unit: TemperatureUnit) -> f64 {
    match unit {
        TemperatureUnit::Kelvin => kelvin,
        TemperatureUnit::Celsius => kelvin - 273.15,
        TemperatureUnit::Fahrenheit => 1.8 * (kelvin - 273.15) + 32.0,
    }
}

pub(super) fn equivalent_potential_temperature(
    vapor: f64,
    temperature: f64,
    pressure_pa: f64,
) -> f64 {
    let vapor = vapor.max(MIN_VAPOR);
    let pressure_hpa = pressure_pa / 100.0;
    let condensation_temperature =
        condensation_temperature(temperature, vapor_pressure(vapor, pressure_hpa));
    theta_e(vapor, temperature, pressure_hpa, condensation_temperature)
}

pub(super) fn vapor_pressure(vapor: f64, pressure_hpa: f64) -> f64 {
    vapor * pressure_hpa / (VAPOR_TO_DRY_AIR_MASS_RATIO + vapor)
}

pub(super) fn condensation_temperature(temperature: f64, vapor_pressure: f64) -> f64 {
    2840.0 / ((temperature.powf(3.5) / vapor_pressure).ln() - 4.805) + 55.0
}

pub(super) fn theta_e(
    vapor: f64,
    temperature: f64,
    pressure_hpa: f64,
    condensation_temperature: f64,
) -> f64 {
    let pressure_exponent = DRY_AIR_EXPONENT * MOIST_EXPONENT_CORRECTION.mul_add(vapor, 1.0);
    let latent_heat_exponent =
        (3376.0 / condensation_temperature - 2.54) * vapor * 0.81_f64.mul_add(vapor, 1.0);
    temperature * (1000.0 / pressure_hpa).powf(pressure_exponent) * latent_heat_exponent.exp()
}
