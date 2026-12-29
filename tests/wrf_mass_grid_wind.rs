mod common;

#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[allow(dead_code)]
#[path = "../src/wrf/wind.rs"]
mod wind;

use common::assert_f64_roundoff;
use wind::destaggered_wind;

#[test]
fn matches_legacy_rounding_and_unit_conversion() {
    let left = 123.4567_f64;
    let right = -123.4444_f64;
    let knots = 1.94384;
    for (left, right, input_f32, expected) in [
        (
            f64::from(left as f32),
            f64::from(right as f32),
            true,
            0x3f88_7ed3_ed52_7e52,
        ),
        (left, right, false, 0x3f88_7ba9_660c_be60),
        (-0.0, -0.0, true, 0x8000_0000_0000_0000),
    ] {
        assert_f64_roundoff(
            destaggered_wind(left, right, input_f32, knots),
            expected,
            0.0,
        );
    }
}
