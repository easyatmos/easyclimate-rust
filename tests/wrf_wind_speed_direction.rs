mod common;

#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[allow(dead_code)]
#[path = "../src/wrf/wind.rs"]
mod wind;

use common::{assert_f64_array_roundoff, assert_f64_roundoff};
use wind::wind_speed_direction;

#[test]
fn matches_frozen_speed_after_lambert_rotation() {
    let components = std::hint::black_box([
        f64::from_bits(0xc00c_3808_3228_b543),
        f64::from_bits(0x4011_2cea_50be_818f),
    ]);
    assert_f64_roundoff(
        wind_speed_direction(components)[0],
        0x4016_3a4d_0469_8097,
        0.0,
    );
}

#[test]
fn matches_frozen_calm_quadrants_and_asymmetric_vectors() {
    for (u, v, speed, direction) in [
        (0.0, 0.0, 0, 0x4070_e000_0000_0000),
        (-0.0, 0.0, 0, 0x4056_8000_0000_0000),
        (1.0, 1.0, 0x3ff6_a09e_667f_3bcd, 0x406c_2000_0000_0000),
        (-1.0, 1.0, 0x3ff6_a09e_667f_3bcd, 0x4060_e000_0000_0000),
        (-1.0, -1.0, 0x3ff6_a09e_667f_3bcd, 0x4046_8000_0000_0000),
        (1.0, -1.0, 0x3ff6_a09e_667f_3bcd, 0x4073_b000_0000_0000),
        (
            1.234567,
            -3.456789,
            0x400d_5d74_c7d2_2427,
            0x4075_4589_f77d_d0f4,
        ),
        (
            -4.567891,
            -2.345678,
            0x4014_8a33_722d_d2f1,
            0x404f_68cf_f8ca_f180,
        ),
    ] {
        let components = std::hint::black_box([u, v]);
        assert_f64_array_roundoff(wind_speed_direction(components), [speed, direction], 0.0);
    }
}
