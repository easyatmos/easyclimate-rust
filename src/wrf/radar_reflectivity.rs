use super::precision::round_input;
use super::temperature::temperature_kelvin;

const FREEZING_K: f64 = 273.15;

// These factors include the frozen Fortran compiler's constant-folding of **.
const RAIN_FACTOR: f64 = 546_160_414_212_904.06;
const ICE_FACTORS: [f64; 2] = [68_796_799_925_278.76, 97_293_367_502_197.55];
const LIQUID_SKIN_FACTORS: [f64; 2] = [307_128_571_094_994.44, 434_345_390_634_810.44];
const FIXED_INTERCEPT_POWERS: [f64; 3] = [
    150_424.123_723_455_73,
    299_069.756_244_244_1,
    89_442.719_099_991_59,
];

#[derive(Clone, Copy)]
pub(super) struct ReflectivityOptions {
    pub snow_present: bool,
    pub variable_intercepts: bool,
    pub liquid_skin: bool,
}

pub(super) fn reflectivity_from_state(
    [theta, pressure, base_pressure, vapor, rain, snow, graupel]: [f64; 7],
    [theta_f32, pressure_f32]: [bool; 2],
    options: ReflectivityOptions,
) -> f64 {
    let pressure = round_input(pressure + base_pressure, pressure_f32);
    let theta = round_input(theta + 300.0, theta_f32);
    let kelvin = round_input(temperature_kelvin(pressure, theta), pressure_f32);
    round_input(
        reflectivity([pressure, kelvin, vapor, rain, snow, graupel], options),
        pressure_f32,
    )
}

pub(super) fn reflectivity(
    [pressure, kelvin, vapor, rain, snow, graupel]: [f64; 6],
    options: ReflectivityOptions,
) -> f64 {
    let [vapor, mut rain, mut snow, graupel] = [vapor, rain, snow, graupel].map(|q| q.max(0.0));
    if !options.snow_present && kelvin < FREEZING_K {
        snow = rain;
        rain = 0.0;
    }
    let virtual_temperature = kelvin * (0.622 + vapor) / (0.622 * (1.0 + vapor));
    let density = pressure / (287.0 * virtual_temperature);
    let [snow_factor, graupel_factor] = if options.liquid_skin && kelvin > FREEZING_K {
        LIQUID_SKIN_FACTORS
    } else {
        ICE_FACTORS
    };
    let [rain_power, snow_power, graupel_power] = if options.variable_intercepts {
        variable_intercept_powers(kelvin, density, rain, graupel)
    } else {
        FIXED_INTERCEPT_POWERS
    };
    let rain_reflectivity = RAIN_FACTOR * (density * rain).powf(1.75) / rain_power;
    let snow_reflectivity = snow_factor * (density * snow).powf(1.75) / snow_power;
    let graupel_reflectivity = graupel_factor * (density * graupel).powf(1.75) / graupel_power;
    let total = rain_reflectivity + snow_reflectivity + graupel_reflectivity;
    10.0 * total.max(0.001).log10()
}

fn variable_intercept_powers(kelvin: f64, density: f64, rain: f64, graupel: f64) -> [f64; 3] {
    let celsius = (kelvin - FREEZING_K).min(-0.001);
    let snow_intercept = (2e6 * (-0.12 * celsius).exp()).min(2e8);
    let graupel_intercept = if graupel > 1e-15 {
        (2.38 * (1_256.637_061_435_917_3 / (density * graupel)).powf(0.92)).clamp(1e4, 5e7)
    } else {
        5e7
    };
    let rain_intercept = if rain > 1e-15 {
        ((0.0001 - rain) / 0.000025)
            .tanh()
            .mul_add(4_996_000_000.0, 5_004_000_000.0)
    } else {
        1e10
    };
    [rain_intercept, snow_intercept, graupel_intercept].map(|value| value.powf(0.75))
}

pub(super) fn maximum_reflectivity(column: impl Iterator<Item = f64>) -> f64 {
    let mut maximum = f64::NEG_INFINITY;
    for value in column {
        if value.is_nan() {
            return value;
        }
        maximum = maximum.max(value);
    }
    maximum
}

pub(super) fn reflectivity_input_valid(value: f64, missing: &[f64]) -> bool {
    value.is_finite() && !missing.contains(&value)
}

pub(super) fn snow_present(values: impl Iterator<Item = f64>, missing: &[f64]) -> bool {
    values
        .into_iter()
        .any(|value| value != 0.0 && reflectivity_input_valid(value, missing))
}
