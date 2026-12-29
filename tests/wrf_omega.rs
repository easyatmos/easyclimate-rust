mod common;

#[allow(dead_code)]
#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[allow(dead_code)]
#[path = "../src/wrf/geopotential.rs"]
mod geopotential;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/omega.rs"]
mod omega;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::{assert_f32_roundoff, assert_f64_roundoff};
use omega::omega_from_state;

#[test]
fn matches_fortran_omega_reference() {
    let single = |value: f32| f64::from(value);
    let w = [0.382777, 0.349451, -1.18221].map(single);
    for (theta, p, pb, qv, wind, expected) in [
        (
            2.987123,
            3000.012,
            90000.235,
            0.0126251,
            [w[0], w[1]],
            0xc00f_2320_95ad_27bf,
        ),
        (
            4.0313,
            525.023,
            76023.75,
            0.001023,
            [w[1], w[2]],
            0x400e_ec35_3957_c9df,
        ),
    ] {
        let state = [single(theta), single(p), single(pb), qv, wind[0], wind[1]];
        assert_f64_roundoff(omega_from_state(state, [true; 3]), expected, 0.0);
    }
}

#[test]
fn labeled_omega_rounds_full_theta_before_computing_temperature() {
    let state = [
        2.566_846_4,
        370.398_44,
        99_665.695,
        0.022_821_443,
        9.645_381_2e-5,
        9.510_818_2e-5,
    ]
    .map(f64::from);
    assert_f32_roundoff(omega_from_state(state, [true; 3]) as f32, 0xba8b_f6e7, 0.0);
}
