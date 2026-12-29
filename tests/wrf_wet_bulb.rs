mod common;

#[allow(dead_code)]
#[path = "../src/wrf/air_temperature.rs"]
mod air_temperature;
#[allow(dead_code)]
#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[allow(dead_code)]
#[path = "../src/wrf/psadiabatic.rs"]
mod psadiabatic;
#[path = "../src/wrf/temperature.rs"]
mod temperature;
#[allow(dead_code)]
#[path = "../src/wrf/wet_bulb.rs"]
mod wet_bulb;

use common::assert_f64_roundoff;
use psadiabatic::AdiabaticTable;
use wet_bulb::wet_bulb_temperature;

#[test]
fn bundled_lookup_matches_wet_bulb_reference() {
    let table = AdiabaticTable::bundled().unwrap();
    for (pressure, temperature, vapor, expected) in [
        (100_000.0, 293.15, 0.0, 0x4071_61c9_239e_189c),
        (100_000.0, 293.15, -0.004, 0x4071_61c9_239e_189c),
        (90_000.0, 292.75, 0.012, 0x4072_1aee_16b7_6806),
        (1000.0, 200.0, 0.0, 0x4069_0000_0000_00b5),
        (115_000.0, 330.0, 0.06, 0x4074_06a7_90d5_422f),
    ] {
        let actual = wet_bulb_temperature(table, pressure, temperature, vapor).unwrap();
        assert_f64_roundoff(actual, expected, 0.0);
    }
}

#[test]
fn reports_an_unusable_lookup_cell() {
    let table = AdiabaticTable::bundled().unwrap();
    let error = wet_bulb_temperature(table, 110_000.0, 390.0, 0.13).unwrap_err();
    assert_eq!(error.pressure, 1100.0);
    assert!(error.theta > 638.0);
}
