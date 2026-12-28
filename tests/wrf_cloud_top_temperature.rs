#![allow(dead_code)]

mod common;

#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

#[path = "../src/wrf/cloud_top_temperature.rs"]
mod cloud_top_temperature;

use cloud_top_temperature::{CloudColumn, surface_pressure};
use common::assert_f64_roundoff;

const MISSING: f64 = -9999.0;

#[test]
fn frozen_cloud_and_clear_columns() {
    let mut column = CloudColumn {
        pressure: &[1000.0, 800.0, 600.0, 400.0],
        temperature: &[295.0, 285.0, 263.0, 238.0],
        liquid: &[0.0, 0.001, 0.004, 0.0],
        ice: Some(&[0.0, 0.0, 0.003, 0.0]),
    };
    // Surface half-level pressure from the frozen kernel's 6500 m column.
    let surface_pressure = surface_pressure(1000.0, 295.0, 10.0, 6500.0);
    assert_f64_roundoff(surface_pressure, 0x409f_7664_7432_6678, 300.0);
    for (threshold, expected) in [(1.0, 0xc02b_bb60_f8cf_bbe0), (3.0, 0xc041_9333_3333_3330)] {
        assert_f64_roundoff(
            column.celsius(surface_pressure, true, threshold, MISSING),
            expected,
            300.0,
        );
    }
    assert_eq!(
        column.celsius(surface_pressure, true, 4.0, MISSING),
        MISSING
    );

    column.ice = None;
    assert_f64_roundoff(
        column.celsius(surface_pressure, true, 1.0, MISSING),
        0xc026_c236_3636_3630,
        300.0,
    );

    column.liquid = &[0.0; 4];
    assert_f64_roundoff(
        column.celsius(surface_pressure, false, 1.0, MISSING),
        0x4035_d999_9999_99a0,
        300.0,
    );
    assert_eq!(
        column.celsius(surface_pressure, true, 1.0, MISSING),
        MISSING
    );
}
