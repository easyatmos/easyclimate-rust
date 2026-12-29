#![allow(dead_code)]

mod common;

#[path = "../src/wrf/cloud_fraction.rs"]
mod cloud_fraction;

#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/relative_humidity.rs"]
mod relative_humidity;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use cloud_fraction::cloud_fraction;
use common::{assert_f64_array_roundoff, assert_f64_roundoff};
use relative_humidity::relative_humidity_percent;

#[test]
fn frozen_bands_use_the_last_level_strictly_below_each_threshold() {
    let humidity = [20.0, 99.0, 82.0, 72.0, 90.0, 77.0, 100.0];
    let heights = [100.0, 300.0, 700.0, 2100.0, 4500.0, 6100.0, 7000.0];
    let pressures = [
        98500.0, 97000.0, 93000.0, 78000.0, 65000.0, 44000.0, 35000.0,
    ];
    let expected = [
        0x3fee_b851_eb85_1eb8,
        0x3fd1_eb85_1eb8_51e8,
        1.0f64.to_bits(),
    ];
    for (vertical, increasing, thresholds) in [
        (heights, true, [300.0, 2000.0, 6000.0]),
        (pressures, false, [97000.0, 80000.0, 45000.0]),
    ] {
        let fractions = cloud_fraction(
            humidity.len(),
            |level| vertical[level],
            |level| humidity[level],
            increasing,
            thresholds,
            -9999.0,
        );
        assert_f64_array_roundoff(fractions, expected, 0.0);
    }
}

#[test]
fn frozen_bands_allow_missing_low_cloud_and_an_empty_mid_band() {
    let humidity = [20.0, 99.0, 82.0, 72.0, 90.0, 77.0, 100.0];
    for (heights, expected) in [
        (
            [500.0, 700.0, 1200.0, 3000.0, 4500.0, 5000.0, 7500.0],
            [
                (-9999.0f64).to_bits(),
                0x3fe3_3333_3333_3334,
                1.0f64.to_bits(),
            ],
        ),
        (
            [100.0, 100.0, 120.0, 130.0, 150.0, 160.0, 170.0],
            [0, 0, 1.0f64.to_bits()],
        ),
    ] {
        let fractions = cloud_fraction(
            humidity.len(),
            |level| heights[level],
            |level| humidity[level],
            true,
            [300.0, 2000.0, 6000.0],
            -9999.0,
        );
        for (fraction, bits) in fractions.into_iter().zip(expected) {
            if f64::from_bits(bits) == -9999.0 {
                assert_eq!(fraction, -9999.0);
            } else {
                assert_f64_roundoff(fraction, bits, 0.0);
            }
        }
    }
}

#[test]
fn frozen_relative_humidity_matches_the_pressure_term_rounding() {
    let reference = [
        (0.012, 95000.0, 294.0, 0x4052_6bea_fa66_1ac8),
        (0.004, 80000.0, 274.0, 0x4053_ba65_e2b9_d940),
        (0.0008, 46000.0, 249.0, 0x4050_eb71_4cc8_1ebc),
        (0.0016, 39000.0, 255.0, 0x4051_018d_3ffa_b62d),
    ];
    for (vapor, pressure, temperature, bits) in reference {
        assert_f64_roundoff(
            relative_humidity_percent(vapor, pressure, temperature),
            bits,
            0.0,
        );
    }
}
