#![allow(dead_code)]

mod common;

#[path = "../src/wrf/radar_reflectivity.rs"]
mod radar_reflectivity;

#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::assert_f64_roundoff;
use radar_reflectivity::{ReflectivityOptions, maximum_reflectivity, reflectivity};

#[test]
fn frozen_reflectivity_options_and_missing_snow() {
    let warm = [95000.0, 280.0, 0.007, 0.00015, 0.0005, 0.0004];
    let cold = [75000.0, 263.0, 0.001, 0.00045, 0.0, 0.0];
    for (variable_intercepts, liquid_skin, expected_warm) in [
        (false, false, 0x4041_7a7d_99a5_1bde),
        (false, true, 0x4044_1f1f_3749_a5d7),
        (true, false, 0x4042_cf6f_24b1_cfbd),
        (true, true, 0x4046_0833_70b0_cca6),
    ] {
        let mut options = ReflectivityOptions {
            snow_present: true,
            variable_intercepts,
            liquid_skin,
        };
        assert_f64_roundoff(reflectivity(warm, options), expected_warm, 0.0);
        let expected_cold = if variable_intercepts {
            0x4042_7d30_a3c6_a366
        } else {
            0x4042_7d30_a3cc_adda
        };
        assert_f64_roundoff(reflectivity(cold, options), expected_cold, 0.0);
        options.snow_present = false;
        let expected_cold = if variable_intercepts {
            0x403c_8758_ae07_1079
        } else {
            0x4038_fef8_5911_1370
        };
        assert_f64_roundoff(reflectivity(cold, options), expected_cold, 0.0);
    }
}

#[test]
fn frozen_reflectivity_floor_and_freezing_boundary() {
    let options = ReflectivityOptions {
        snow_present: false,
        variable_intercepts: true,
        liquid_skin: true,
    };
    assert_eq!(
        reflectivity([94000.0, 295.0, -0.01, -0.005, 0.0, -0.001], options),
        -30.0
    );
    assert_f64_roundoff(
        reflectivity([82000.0, 273.15, 0.004, 0.00008, 0.00012, 0.00008], options),
        0x4037_b356_f8bd_0700,
        0.0,
    );
}

#[test]
fn column_maximum_preserves_missing_layers() {
    assert_eq!(maximum_reflectivity([-30.0, 25.0, 18.0].into_iter()), 25.0);
    assert!(maximum_reflectivity([-30.0, f64::NAN, 18.0].into_iter()).is_nan());
}
