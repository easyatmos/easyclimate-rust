mod common;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[allow(dead_code)]
#[path = "../src/wrf/wind.rs"]
mod wind;

use common::{assert_f64_array_roundoff, assert_f64_roundoff};
use wind::{lambert_cone, rotate_wind};

#[test]
fn preserves_true_latitude_attribute_precision() {
    assert_f64_roundoff(
        lambert_cone(([30.0, 60.0], [true; 2])),
        0x3fe6_e5ec_8f42_57bd,
        1.0,
    );
    assert_f64_roundoff(
        lambert_cone(([30.0, 60.0], [false; 2])),
        0x3fe6_e5ec_71d7_c398,
        1.0,
    );
}

#[test]
fn matches_rotated_wind_from_the_frozen_gallery() {
    let wind = std::hint::black_box([-5.714507102966309, 2.032064914703369]);
    let coordinates = std::hint::black_box([29.643760681152344, -79.44354248046875]);
    let cone = f64::from_bits(0x3fe6_e5ec_8f42_57bd);
    let actual = rotate_wind(wind, coordinates, -98.0, cone);
    assert_f64_array_roundoff(actual, [0xc014_6148_7e22_5026, 0x400a_5274_c62a_78cf], 6.0);
}

#[test]
fn matches_reference_hemisphere_wrap_and_rotation() {
    for (u, v, latitude, longitude, cone, expected) in [
        (
            1.234567,
            0.234567,
            35.2,
            179.75,
            1.0,
            [0xbfb0_e192_0b98_94ff, 0x3ff4_1429_00e6_783b],
        ),
        (
            2.345678,
            -2.345678,
            -35.2,
            -179.75,
            1.0,
            [0xbfff_c1ce_6bcf_e288, 0xc005_4390_c558_b6c0],
        ),
        (
            -3.456789,
            1.456789,
            89.0,
            43.1,
            0.731295,
            [0x4001_a7bd_575f_0dbd, 0x4008_444b_d4a7_bdf0],
        ),
        (
            4.567891,
            -4.567891,
            -45.0,
            -43.1,
            0.731295,
            [0x4019_bf4f_0fc6_70aa, 0xbfe1_7c02_b76a_65b8],
        ),
    ] {
        let actual = rotate_wind([u, v], [latitude, longitude], -98.0, cone);
        for (component, expected_bits) in actual.into_iter().zip(expected) {
            assert_f64_roundoff(component, expected_bits, u.abs().max(v.abs()));
        }
    }
}
