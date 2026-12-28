#![allow(dead_code)]

mod common;

#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/relative_humidity.rs"]
mod relative_humidity;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::assert_f64_roundoff;
use relative_humidity::{relative_humidity_from_state, relative_humidity_from_temperature};

#[test]
fn matches_frozen_mass_state_rounding() {
    let state = [0.00821_f32, 1000.012, 91320.125, 1.57].map(f64::from);
    assert_f64_roundoff(
        relative_humidity_from_state(state, [true, true]),
        0x4047_5b54_77ef_aa6d,
        0.0,
    );
}

#[test]
fn matches_frozen_surface_values_and_propagates_missing_inputs() {
    assert_f64_roundoff(
        relative_humidity_from_temperature([0.00821, 92314.22, 288.55]),
        0x4051_4c3b_7c8f_3203,
        0.0,
    );
    assert_eq!(
        relative_humidity_from_temperature([-0.001, 90000.0, 273.15]),
        0.0
    );
    assert_eq!(
        relative_humidity_from_temperature([0.1, 90000.0, 273.15]),
        100.0
    );
    assert!(relative_humidity_from_temperature([f64::NAN, 90000.0, 273.15]).is_nan());
}
