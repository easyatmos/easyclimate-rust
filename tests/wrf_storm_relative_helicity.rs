mod common;
#[allow(dead_code)]
#[path = "../src/wrf/geopotential.rs"]
mod geopotential;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/storm_relative_helicity.rs"]
mod storm_relative_helicity;

use common::assert_f64_roundoff;
use storm_relative_helicity::{HelicityColumn, helicity_from_state};

const U: &[f64] = &[5.0, 7.2, 11.0, 17.0, 15.0, 22.0, 25.0];
const V: &[f64] = &[2.0, 4.0, 3.0, 3.7, -1.0, -6.0, -8.0];
const HEIGHT: &[f64] = &[600.0, 1300.0, 2400.0, 3500.0, 6000.0, 11000.0, 13000.0];

fn column(latitude: f64) -> HelicityColumn<'static> {
    HelicityColumn {
        u: U,
        v: V,
        height: HEIGHT,
        terrain: 500.0,
        latitude,
    }
}

#[test]
fn matches_fortran_helicity_reference() {
    for (latitude, top, expected) in [
        (41.0, 3000.0, 0x4065_3950_3287_3b74),
        (-41.0, 3000.0, 0x4024_674c_4d06_007f),
        (0.0, 1000.0, 0x4056_9bb2_c828_e892),
        (41.0, 100.0, 0x4043_e463_68c3_99d9),
        (41.0, 1900.0, 0x4065_5fa2_d6fe_679d),
    ] {
        assert_f64_roundoff(column(latitude).integrate(top), expected, 0.0);
    }
}

#[test]
fn thin_columns_have_no_valid_integration() {
    let thin = HelicityColumn {
        u: &U[..2],
        v: &V[..2],
        height: &HEIGHT[..2],
        ..column(41.0)
    };
    assert!(thin.integrate(3000.0).is_nan());
    assert!(column(41.0).integrate(11000.0).is_nan());
    assert_eq!(column(41.0).integrate(99.0).to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn staggered_winds_and_geopotential_preserve_column_results() {
    let geopt: Vec<_> = HEIGHT
        .iter()
        .map(|height| height * geopotential::GRAVITY)
        .collect();
    let mut missing = std::array::from_fn(|_| Vec::new());
    let profiles = [U, U, V, V, geopt.as_slice()];
    let actual = helicity_from_state(profiles, [500.0, 41.0], &missing, 3000.0, [false; 2]);
    assert_f64_roundoff(actual, 0x4065_3950_3287_3b74, 0.0);
    missing[1].push(5.0);
    assert!(helicity_from_state(profiles, [500.0, 41.0], &missing, 3000.0, [false; 2]).is_nan());
}

#[test]
fn storm_motion_matches_reference_trigonometric_result() {
    let mean_u = 0.2291687064911214;
    let mean_v = -3.0520761648803556;
    let u = [-4.0, 0.0, mean_u, mean_u, mean_u];
    let v = [-2.0, 0.0, mean_v, mean_v, mean_v];
    let column = HelicityColumn {
        u: std::hint::black_box(&u),
        v: std::hint::black_box(&v),
        height: &[100.0, 1100.0, 4000.0, 8096.0, 12192.0],
        terrain: 0.0,
        latitude: 41.0,
    };
    assert_f64_roundoff(column.integrate(1000.0), 0x4019_20af_fa05_d46d, 1.0);
}
