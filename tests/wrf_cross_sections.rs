#![allow(dead_code)]

mod common;

#[path = "../src/wrf/cross_sections.rs"]
mod cross_sections;
#[path = "../src/wrf/interplevel.rs"]
mod interplevel;
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/parallel.rs"]
mod parallel;

use common::assert_f64_roundoff;
use cross_sections::{HorizontalSample, VerticalProfile};

#[test]
fn horizontal_sampling_preserves_reference_rounding_and_extrapolation() {
    let field = [75.3, 114.7, 53.4, -54.2];
    let points = [(0.125, 0.7), (1.0, 1.0), (1.25, 0.4), (-0.5, 0.25)];
    let expected = [
        0x404a_0428_f5c2_8f5c,
        0xc04b_1999_9999_999a,
        0x4045_251e_b851_eb88,
        0x4051_2000_0000_0000,
    ];
    for ((x, y), bits) in points.into_iter().zip(expected) {
        assert_f64_roundoff(HorizontalSample::new(2, 2, x, y).at(&field), bits, 0.0);
    }
}

#[test]
fn profile_includes_lower_endpoint_in_both_directions() {
    let missing = -9999.0;
    let expected = [
        0xc0c3_8780_0000_0000,
        0x4052_d333_3333_3333,
        0x4057_7da4_6102_b1db,
        0xc0c3_8780_0000_0000,
    ];
    for (field, vertical) in [([75.3, 114.7], [0.0, 19.0]), ([114.7, 75.3], [19.0, 0.0])] {
        let profile = VerticalProfile::new(&field, &vertical);
        let actual = [-1.0, 0.0, 9.0, 19.0].map(|target| profile.at(target, missing));
        assert_eq!([actual[0], actual[3]], [missing; 2]);
        for (value, bits) in actual[1..3].iter().zip(&expected[1..3]) {
            assert_f64_roundoff(*value, *bits, 0.0);
        }
    }
}
