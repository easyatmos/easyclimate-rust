#![allow(dead_code)]

mod common;

#[path = "../src/wrf/geopotential.rs"]
mod geopotential;
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;

use common::assert_f64_roundoff;
use geopotential::{geopotential, geopotential_height};
use missing::integer_with_missing;

#[test]
fn distinguishes_integer_fill_values_with_the_same_float_representation() {
    let sentinel = (1 << 53) + 1;
    assert!(integer_with_missing(sentinel, true, &[sentinel], &[]).is_nan());
    assert_eq!(
        integer_with_missing(sentinel - 1, true, &[sentinel], &[]).to_bits(),
        ((sentinel - 1) as f64).to_bits()
    );
    assert_eq!(
        integer_with_missing(u64::MAX, true, &[], &[]).to_bits(),
        (-1.0_f64).to_bits()
    );
}

#[test]
fn matches_frozen_gallery_height_before_and_after_terrain_subtraction() {
    let lower = [0.0, f64::from(f32::from_bits(0x461f_a105))];
    let upper = [
        f64::from(f32::from_bits(0x40ad_f1c8)),
        f64::from(f32::from_bits(0x4627_0f19)),
    ];
    let terrain = f64::from(f32::from_bits(0x4482_2d31));
    let interface = geopotential(&lower, &[], true);
    let mass = geopotential(&[lower[0], lower[1], upper[0], upper[1]], &[], true);
    assert_f64_roundoff(
        geopotential_height(mass, None, 1.0),
        0x4090_a7b4_0d91_e02a,
        0.0,
    );
    assert_f64_roundoff(
        geopotential_height(mass, Some(terrain), 3.28084),
        0x4054_1b36_8d3d_f946,
        0.0,
    );
    assert_f64_roundoff(
        geopotential_height(interface, Some(terrain), 1.0),
        0x3f17_d855_9800_0000,
        0.0,
    );
    assert!(geopotential_height(mass, Some(f64::NAN), 1.0).is_nan());
}

#[test]
fn rounds_staggered_sums_before_pairing_mass_levels() {
    let lower = [16_777_216.0, 1.0];
    let upper = [-16_777_216.0, 3.0];
    let pair = [lower[0], lower[1], upper[0], upper[1]];
    assert_eq!(
        geopotential(&lower, &[], true).to_bits(),
        16_777_216.0_f64.to_bits()
    );
    assert_eq!(
        geopotential(&upper, &[], true).to_bits(),
        (-16_777_213.0_f64).to_bits()
    );
    assert_eq!(geopotential(&pair, &[], true).to_bits(), 1.5_f64.to_bits());
    assert_eq!(geopotential(&pair, &[], false).to_bits(), 2.0_f64.to_bits());
    assert_eq!(
        geopotential(&[16_777_216.0, 0.0, 1.0, 0.0], &[], true).to_bits(),
        8_388_608.0_f64.to_bits(),
    );
}

#[test]
fn converts_mass_height_with_wrf_gravity() {
    assert_eq!(
        geopotential(&[100.0], &[], false).to_bits(),
        981.0_f64.to_bits()
    );
}

#[test]
fn missing_interfaces_propagate_to_the_mass_level() {
    let missing = [vec![], vec![], vec![-9999.0], vec![]];
    assert!(geopotential(&[100.0, 0.0, -9999.0, 0.0], &missing, true).is_nan());
}

#[test]
fn classifies_missing_sentinels_using_integer_width_and_signedness() {
    let signed = missing::IntegerDtype {
        bits: 16,
        signed: true,
    };
    let (integer, floating) = signed.classify(
        [(-1, 64, true), (32768, 16, false), (1, 64, false)],
        vec![2.5],
    );
    assert_eq!(integer, [u64::MAX]);
    assert_eq!(floating, [2.5, 1.0]);

    let unsigned = missing::IntegerDtype {
        bits: 64,
        signed: false,
    };
    let (integer, floating) = unsigned.classify(
        [(i128::from(u64::MAX), 64, false), (-1, 64, true)],
        Vec::new(),
    );
    assert_eq!(integer, [u64::MAX]);
    assert_eq!(floating, [-1.0]);
}
