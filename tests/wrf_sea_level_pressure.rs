#![allow(dead_code)]

mod common;

#[path = "../src/wrf/geopotential.rs"]
mod geopotential;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/sea_level_pressure.rs"]
mod sea_level_pressure;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::assert_f64_roundoff;
use sea_level_pressure::{ColumnError, SeaLevelPressure, first_error, prepare_slp_state};

const HEIGHT: [f64; 4] = [700.0, 1600.0, 2500.0, 3400.0];
const TEMPERATURE: [f64; 4] = [295.45, 289.6, 283.75, 277.9];
const VAPOR: [f64; 4] = [0.012; 4];

#[test]
fn scans_past_the_exact_100_hpa_boundary() {
    let pressure = [100_000.0, 90_000.0, 85_000.0, 75_000.0];
    let columns = SeaLevelPressure::new(&HEIGHT, &TEMPERATURE, &pressure, &VAPOR, 1, 4);
    assert_f64_roundoff(columns.at(0).unwrap(), 0x4090_f69e_7ba2_7526, 0.0);
}

#[test]
fn reports_missing_level_before_a_collapsed_bracket() {
    let pressure = [100_000.0, 100_000.0, 85_000.0, 90_000.0];
    let columns = SeaLevelPressure::new(&HEIGHT, &TEMPERATURE, &pressure, &VAPOR, 2, 2);
    let results = [columns.at(0), columns.at(1)];
    assert_eq!(results[0], Err(ColumnError::CollapsedBracket));
    assert_eq!(results[1], Err(ColumnError::MissingLevel(1000.0)));
    assert_eq!(
        first_error(&results),
        Some((1, ColumnError::MissingLevel(1000.0)))
    );
}

#[test]
fn matches_frozen_staggered_height_and_thermodynamic_rounding() {
    let single = |value: f32| f64::from(value);
    let theta = [0.14311, 3.061, 9.63, 12.54].map(single);
    let p = [190.52, 40.21, -240.37, -80.91].map(single);
    let pb = [100000.0, 95682.33, 89005.63, 77514.13].map(single);
    let vapor = [0.0113, -0.0011, 0.0051, 0.0024].map(single);
    let ph = [25.775, 12.067, 62.337, 41.3, -12.45].map(single);
    let phb = [4892.223, 11219.77, 18115.32, 25243.101, 40155.23].map(single);
    let [height, temperature, pressure, vapor] =
        prepare_slp_state([&theta, &p, &pb, &vapor, &ph, &phb], 1, [true; 3]);
    let columns = SeaLevelPressure::new(&height, &temperature, &pressure, &vapor, 1, 4);
    assert_f64_roundoff(columns.at(0).unwrap(), 0x409134a5dc88eff6, 0.0);
}
