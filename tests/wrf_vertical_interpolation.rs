mod common;

#[path = "../src/wrf/vertical_interpolation.rs"]
mod vertical_interpolation;

use common::assert_f64_array_roundoff;
use vertical_interpolation::{InterpolationError, MonotonicColumn, ThermalInterpolation};

#[test]
fn error_messages_match_the_fortran_wrapper() {
    assert_eq!(
        InterpolationError::LogOfZero.message(),
        "Pres=0.  Unable to take log of 0."
    );
    assert_eq!(
        InterpolationError::CollapsedBracket.message(),
        "bad difference in vcp's"
    );
}

#[test]
fn monotonic_uses_original_neighbors_on_either_side_of_300_hpa() {
    let pressure = [850.0, 600.0, 310.0, 300.0, 280.0, 100.0];
    let value = [320.0, 305.0, 312.0, 301.0, 310.0, 350.0];
    let column = MonotonicColumn::new(pressure.len(), |k| pressure[k], true, 0.01);
    let actual = std::array::from_fn(|k| column.at(k, |k| value[k]));
    assert_f64_array_roundoff(
        actual,
        [
            0x4073_1028_f5c2_8f5c,
            0x4073_1000_0000_0000,
            0x4072_d028_f5c2_8f5c,
            0x4072_d000_0000_0000,
            0x4073_6000_0000_0000,
            0x4075_e000_0000_0000,
        ],
        0.0,
    );
}

#[test]
fn interpolation_uses_first_top_bracket_and_endpoint_extrapolation() {
    let value = [11.0, 17.0, 43.0, 71.0];
    let coordinate = [300.0, 340.0, 320.0, 360.0];
    let interp = ThermalInterpolation::new(-9999.0, true, true);
    let actual = [299.0, 300.0, 330.0, 360.0, 361.0].map(|target| {
        interp
            .at(value.len(), |k| value[k], |k| coordinate[k], target)
            .unwrap()
    });
    assert_f64_array_roundoff(
        actual,
        [
            0x4026_0000_0000_0000,
            0x4026_0000_0000_0000,
            0x4049_2858_77d5_7e38,
            0x4051_c000_0000_0000,
            0x4051_c000_0000_0000,
        ],
        0.0,
    );
}

#[test]
fn reports_invalid_log_and_collapsed_brackets_and_preserves_missing_bits() {
    let missing = -9999.0_f64;
    let interp = ThermalInterpolation::new(missing, true, true);
    assert_eq!(
        interp.at(2, |k| [1.0, 2.0][k], |k| [0.0, 1.0][k], 0.0),
        Err(InterpolationError::LogOfZero),
    );
    assert_eq!(
        interp.at(2, |k| [1.0, 2.0][k], |_| 340.0, 340.0),
        Err(InterpolationError::CollapsedBracket),
    );
    assert_eq!(
        interp
            .at(2, |k| [1.0, missing][k], |k| [300.0, 340.0][k], 320.0)
            .unwrap()
            .to_bits(),
        missing.to_bits(),
    );
}
