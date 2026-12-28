mod common;

#[path = "../src/wrf/dewpoint.rs"]
mod dewpoint;
#[allow(dead_code)]
#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/pressure.rs"]
mod pressure;
#[allow(dead_code)]
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::assert_f64_roundoff;
use dewpoint::{dewpoint_celsius, dewpoint_from_state};
use equivalent_potential_temperature::TemperatureUnit;

#[test]
fn clamps_dry_and_negative_water_vapor_at_the_reference_floor() {
    for vapor in [-0.001, 0.0, 1e-20, f64::NAN] {
        assert_f64_roundoff(
            dewpoint_celsius(1000.0, vapor),
            0xc054_1ca9_b7e8_95a6,
            300.0,
        );
    }
}

#[test]
fn matches_the_legacy_dewpoint_and_unit_conversions() {
    assert_f64_roundoff(
        dewpoint_celsius(986.1277, 0.0119835),
        0x4030_6695_2cb9_c3c2,
        300.0,
    );
    for (unit, single, double) in [
        (
            TemperatureUnit::Celsius,
            0x4030_6695_35e8_3d07,
            0x4030_6695_2cb9_c3c2,
        ),
        (
            TemperatureUnit::Kelvin,
            0x4072_18cf_b9c4_ea36,
            0x4072_18cf_b932_02a2,
        ),
        (
            TemperatureUnit::Fahrenheit,
            0x404e_c2b9_7d51_03b4,
            0x404e_c2b9_750d_9694,
        ),
    ] {
        let surface_pressure = 98_612.77;
        let vapor = 0.0119835;
        let actual_single =
            dewpoint_from_state(f64::from(surface_pressure as f32), None, vapor, true, unit);
        let actual_double = dewpoint_from_state(surface_pressure, None, vapor, false, unit);
        assert_f64_roundoff(actual_single, single, 300.0);
        assert_f64_roundoff(actual_double, double, 300.0);
    }
}

#[test]
fn rounds_the_mass_grid_pressure_sum_before_scaling_and_propagates_missing_inputs() {
    let pressure = f64::from(-612.945_4_f32);
    let base = f64::from(93_607.16_f32);
    let vapor = 0.0119835;
    let unit = TemperatureUnit::Celsius;
    let actual = dewpoint_from_state(pressure, Some(base), vapor, true, unit);
    assert_f64_roundoff(actual, 0x402e_f748_d356_de64, 300.0);
    assert!(dewpoint_from_state(pressure, Some(f64::NAN), vapor, true, unit).is_nan());
    assert!(dewpoint_from_state(pressure, Some(base), f64::NAN, true, unit).is_nan());
}
