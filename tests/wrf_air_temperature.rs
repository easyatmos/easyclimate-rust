mod common;

#[path = "../src/wrf/air_temperature.rs"]
mod air_temperature;
#[allow(dead_code)]
#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use air_temperature::{potential_temperature_from_perturbation, temperature_from_state};
use common::{assert_f32_roundoff, assert_f64_roundoff};
use equivalent_potential_temperature::TemperatureUnit;

#[test]
fn preserves_frozen_reference_rounding_at_each_temperature_stage() {
    for (fields, batch_bits, volume_bits, double_bits) in [
        (
            [1.234567, -612.94537, 93_607.16],
            0x41af_2e70,
            0x4035_e5cd_9999_99a0,
            0x4035_e5ce_d806_34b0,
        ),
        (
            [19.234567, 4201.16, 58_401.125],
            0x40c3_3140,
            0x4018_6626_6666_6680,
            0x4018_6629_9b35_a040,
        ),
    ] {
        let single = fields.map(|value| f64::from(value as f32));
        assert_f32_roundoff(
            temperature_from_state(single, None, [true, true, true], TemperatureUnit::Celsius)
                as f32,
            batch_bits,
            300.0,
        );
        assert_f64_roundoff(
            temperature_from_state(single, None, [true, true, false], TemperatureUnit::Celsius),
            volume_bits,
            300.0,
        );
        assert_f64_roundoff(
            temperature_from_state(
                fields,
                None,
                [false, false, false],
                TemperatureUnit::Celsius,
            ),
            double_bits,
            300.0,
        );
    }
}

#[test]
fn propagates_missing_state() {
    for state in [
        [f64::NAN, 1000.0, 99_000.0],
        [0.0, f64::NAN, 99_000.0],
        [0.0, 1000.0, f64::NAN],
    ] {
        assert!(
            temperature_from_state(state, None, [true, true, true], TemperatureUnit::Celsius)
                .is_nan()
        );
    }
}

#[test]
fn kelvin_and_fahrenheit_match_reference_volume_and_batch_rounding() {
    let state = [1.234567_f32, -612.945_4, 93_607.16].map(f64::from);
    let kelvin = TemperatureUnit::Kelvin;
    let fahrenheit = TemperatureUnit::Fahrenheit;
    for convert_as_single in [false, true] {
        let result = temperature_from_state(state, None, [true, true, convert_as_single], kelvin);
        assert_f32_roundoff(result as f32, 0x4393_861a, 300.0);
    }
    let batch = temperature_from_state(state, None, [true, true, true], fahrenheit);
    let volume = temperature_from_state(state, None, [true, true, false], fahrenheit);
    assert_f32_roundoff(batch as f32, 0x428e_d4e6, 300.0);
    assert_f64_roundoff(volume, 0x4051_da9c_851e_b855, 300.0);
}

#[test]
fn potential_temperature_preserves_reference_units_and_rounded_addition() {
    let theta = 1.234567;
    for (unit, single_bits, double_bits) in [
        (TemperatureUnit::Kelvin, 0x4396_9e06, 0x4072_d3c0_c953_9b89),
        (TemperatureUnit::Celsius, 0x41e0_ad30, 0x403c_15a6_2ed3_5230),
        (
            TemperatureUnit::Fahrenheit,
            0x42a5_1abc,
            0x4054_a357_9512_4b62,
        ),
    ] {
        let single = potential_temperature_from_perturbation(f64::from(theta as f32), true, unit);
        let double = potential_temperature_from_perturbation(theta, false, unit);
        assert_f32_roundoff(single as f32, single_bits, 300.0);
        assert_f64_roundoff(double, double_bits, 300.0);
        assert!(potential_temperature_from_perturbation(f64::NAN, true, unit).is_nan());
    }
}

#[test]
fn virtual_temperature_preserves_dry_moist_and_negative_vapor_rounding() {
    let fields = [
        (
            [1.234567_f32, -612.945_4, 93_607.16],
            0.0_f32,
            [0x4393_861a, 0x41af_2e70, 0x428e_d4e6],
        ),
        (
            [19.234567_f32, 4201.16, 58_401.125],
            0.0123789,
            [0x438c_a994, 0x4102_cc20, 0x423a_dbdb],
        ),
        (
            [3.123_f32, 500.0, 99_000.0],
            -0.0045,
            [0x4396_edc8, 0x41e5_a950, 0x42a7_58fe],
        ),
    ];
    for (state, vapor, bits) in fields {
        let state = state.map(f64::from);
        for (unit, expected) in [
            TemperatureUnit::Kelvin,
            TemperatureUnit::Celsius,
            TemperatureUnit::Fahrenheit,
        ]
        .into_iter()
        .zip(bits)
        {
            let result = temperature_from_state(state, Some(f64::from(vapor)), [true; 3], unit);
            assert_f32_roundoff(result as f32, expected, 300.0);
        }
    }
}
