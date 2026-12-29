mod common;
#[allow(dead_code)]
#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[allow(dead_code)]
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::{assert_f32_roundoff, assert_f64_roundoff};
use equivalent_potential_temperature::{
    EthPrecision, TemperatureUnit, equivalent_potential_temperature,
    equivalent_potential_temperature_from_state,
};

#[test]
fn applies_reference_vapor_floor() {
    for vapor in [-0.002, 0.0, 1e-15, f64::NAN] {
        let actual = equivalent_potential_temperature(vapor, 260.3, 70_000.0);
        assert_f64_roundoff(actual, 0x4072_039a_34dc_1e69, 300.0);
    }
}

#[test]
fn preserves_moist_exponent_rounding() {
    let actual = equivalent_potential_temperature(
        0.022370796764787843,
        275.0286411983376,
        79897.30471409824,
    );
    assert_f64_roundoff(actual, 0x4076_5145_e378_7f7d, 300.0);
}

#[test]
fn stage2_state_and_unit_conversions_preserve_reference_rounding() {
    let rows = [
        (
            [0.000011, -1123.4567, 72591.73, -0.002],
            [0x4396_0000, 0x41d6_ccd0, 0x42a0_a8f7],
            [
                0x4072_c000_0b88_cac2,
                0x403a_d99a_5226_45c0,
                0x4054_151f_0b5e_05ca,
            ],
        ),
        (
            [1.234567, -612.94537, 93607.16, 0.0123789],
            [0x43a8_f30a, 0x4281_7f5c, 0x4314_8c39],
            [
                0x4075_1e61_5398_90b4,
                0x4050_2feb_b4c8_a938,
                0x4062_9187_55e7_cb80,
            ],
        ),
        (
            [19.234567, 4201.16, 58401.125, 0.00054],
            [0x43a0_9f0c, 0x4240_5ec8, 0x42ed_221a],
            [
                0x4074_13e1_9b89_4eb7,
                0x4048_0bd9_a917_4288,
                0x405d_a443_e4fb_557b,
            ],
        ),
    ];
    let single_precision = EthPrecision {
        theta_f32: true,
        pressure_f32: true,
        vapor_f32: true,
    };
    let double_precision = EthPrecision {
        theta_f32: false,
        pressure_f32: false,
        vapor_f32: false,
    };
    for (state, bits32, bits64) in rows {
        let state32 = state.map(|value| f64::from(value as f32));
        for (index, unit) in [
            TemperatureUnit::Kelvin,
            TemperatureUnit::Celsius,
            TemperatureUnit::Fahrenheit,
        ]
        .into_iter()
        .enumerate()
        {
            assert_f32_roundoff(
                equivalent_potential_temperature_from_state(state32, single_precision, unit) as f32,
                bits32[index],
                300.0,
            );
            // Conversion can carry the Kelvin calculation's roundoff into smaller values.
            assert_f64_roundoff(
                equivalent_potential_temperature_from_state(state, double_precision, unit),
                bits64[index],
                300.0,
            );
        }
    }
}
