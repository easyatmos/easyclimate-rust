mod common;

#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::assert_f64_roundoff;
use std::hint::black_box;
use temperature::temperature_kelvin;

#[test]
fn reference_uses_double_precision_pow_then_multiplication() {
    for (pressure, theta, expected) in [
        (100000.0, 299.5, 0x4072_b800_0000_0000),
        (93217.67578125, 301.5380859375, 0x4072_78c2_d96d_4d89),
        (52127.334, 336.57, 0x4071_7682_453d_0bb0),
        (4000.0, 537.9, 0x406a_cdd5_08f9_b9c6),
        (-0.0, -300.0, 0x8000_0000_0000_0000),
    ] {
        let (pressure, theta) = black_box((pressure, theta));
        assert_f64_roundoff(temperature_kelvin(pressure, theta), expected, 0.0);
    }
}
