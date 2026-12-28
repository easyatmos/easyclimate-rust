mod common;

#[path = "../src/wrf/field_arithmetic/mod.rs"]
mod field_arithmetic;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/pressure.rs"]
mod pressure;

use common::assert_f64_roundoff;
use pressure::full_pressure;

#[test]
fn pressure_units_convert_after_rounding_the_sum() {
    let pressure = f64::from(370.399_f32);
    let base_pressure = Some(99_665.695_312_5);
    for (factor, expected) in [
        (None, 0x40f8_6c41_8000_0000),
        (Some(0.01), 0x408f_42e3_3333_3333),
        (Some(760.0 / 101_325.0), 0x4087_72a8_c592_fb02),
        (
            Some((760.0 / 101_325.0) * 1.000000142466321),
            0x4087_72a8_fd9e_7751,
        ),
        (Some(1.0 / 101_325.0), 0x3fef_97cb_2527_0c24),
    ] {
        assert_f64_roundoff(
            full_pressure(pressure, base_pressure, factor, [true, false]),
            expected,
            0.0,
        );
    }
}

#[test]
fn direct_pressure_can_convert_in_input_precision() {
    let pressure = 100_036.093_75;
    let result = full_pressure(pressure, None, Some(0.01), [false, true]);
    assert_eq!(result, f64::from(1_000.360_9_f32));
}

#[test]
fn half_precision_rounds_each_paired_intermediate() {
    assert_eq!(
        field_arithmetic::half_field(&[16.0], Some(0.01), false),
        0.16
    );
    assert_eq!(
        field_arithmetic::half_field(&[16.0], Some(0.01), true),
        0.1600341796875
    );
    assert_eq!(field_arithmetic::half_sum(2048.0, 1.0), 2048.0);
    assert_eq!(
        field_arithmetic::paired_half_sum([2048.0, 1.0, -2048.0, 1.0]),
        1.0
    );
}

#[test]
fn paired_integer_sum_wraps_without_losing_low_bits() {
    assert_eq!(
        field_arithmetic::paired_integer_sum([i64::MAX, 2, i64::MAX, 1]),
        1
    );
}
