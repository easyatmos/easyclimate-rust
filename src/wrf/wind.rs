use super::precision::round_input;

const RADIANS_PER_DEGREE: f64 = std::f64::consts::PI / 180.0;
const DEGREES_PER_RADIAN: f64 = 180.0 / std::f64::consts::PI;

pub(super) fn wind_speed_direction([u, v]: [f64; 2]) -> [f64; 2] {
    let speed = u.mul_add(u, v * v).sqrt();
    let direction = (-DEGREES_PER_RADIAN).mul_add(v.atan2(u), 270.0) % 360.0;
    [speed, direction]
}

pub(super) fn destaggered_wind(left: f64, right: f64, input_f32: bool, factor: f64) -> f64 {
    let sum = round_input(left + right, input_f32);
    (0.5 * sum) * factor
}

pub(super) fn rotate_wind(
    [u, v]: [f64; 2],
    [latitude, longitude]: [f64; 2],
    central_longitude: f64,
    cone: f64,
) -> [f64; 2] {
    if latitude.is_nan() {
        return [f64::NAN; 2];
    }
    let mut delta = longitude - central_longitude;
    if delta > 180.0 {
        delta -= 360.0;
    }
    if delta < -180.0 {
        delta += 360.0;
    }
    if latitude < 0.0 {
        delta = -delta;
    }
    let angle = delta * cone * RADIANS_PER_DEGREE;
    let cos = angle.cos();
    let sin = separate_sine(angle);
    [v.mul_add(sin, u * cos), v.mul_add(cos, -(u * sin))]
}

// LLVM combines paired sin/cos calls on macOS. The frozen Fortran calls
// them separately, and the combined routine can round differently.
#[inline(never)]
fn separate_sine(angle: f64) -> f64 {
    angle.sin()
}

pub(super) fn lambert_cone(
    ([first, second], [first_f32, second_f32]): ([f64; 2], [bool; 2]),
) -> f64 {
    let difference = round_input(first - second, first_f32 && second_f32);
    let distance_to_pole = round_input(second - 90.0, second_f32);
    if difference.abs() > 0.1 && distance_to_pole.abs() > 0.1 {
        let log_cos = |latitude: f64, single_precision| {
            let radians = round_input(RADIANS_PER_DEGREE, single_precision);
            round_input(latitude * radians, single_precision).cos().ln()
        };
        let numerator = log_cos(first, first_f32) - log_cos(second, second_f32);
        let latitude_term = |latitude: f64, single_precision| {
            let half = round_input(latitude / 2.0, single_precision);
            ((45.0 - half.abs()) * RADIANS_PER_DEGREE).tan().ln()
        };
        numerator / (latitude_term(first, first_f32) - latitude_term(second, second_f32))
    } else {
        (first.abs() * RADIANS_PER_DEGREE).sin()
    }
}

pub(super) fn scale_wind(wind: f64, wind_f32: bool, conversion_f32: bool, factor: f64) -> f64 {
    if conversion_f32 {
        f64::from(wind as f32 * factor as f32)
    } else {
        round_input(wind, wind_f32) * factor
    }
}
