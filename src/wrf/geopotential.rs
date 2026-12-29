use super::missing::float_with_missing;
use super::precision::round_input;

pub(super) const GRAVITY: f64 = 9.81;

pub(super) fn geopotential_height(geopotential: f64, terrain: Option<f64>, factor: f64) -> f64 {
    let height = geopotential / GRAVITY;
    let height = match terrain {
        Some(terrain) => height - terrain,
        None => height,
    };
    height * factor
}

pub(super) fn height_from_fields(
    values: &[f64],
    input_missing: &[Vec<f64>],
    single_precision: bool,
    paired_sum: bool,
    terrain: Option<(f64, &[f64])>,
    factor: f64,
) -> f64 {
    let geopt = if paired_sum {
        0.5 * values[0]
    } else {
        geopotential(values, input_missing, single_precision)
    };
    let terrain = terrain.map(|(value, missing)| float_with_missing(value, missing));
    geopotential_height(geopt, terrain, factor)
}

pub(super) fn geopotential(
    values: &[f64],
    input_missing: &[Vec<f64>],
    single_precision: bool,
) -> f64 {
    if values
        .iter()
        .zip(input_missing)
        .any(|(value, missing)| missing.contains(value))
    {
        return f64::NAN;
    }
    match *values {
        [height] => height * GRAVITY,
        [ph, phb] => round_input(ph + phb, single_precision),
        [lower_ph, lower_phb, upper_ph, upper_phb] => {
            let lower = round_input(lower_ph + lower_phb, single_precision);
            let upper = round_input(upper_ph + upper_phb, single_precision);
            0.5 * round_input(lower + upper, single_precision)
        }
        _ => unreachable!("geopotential needs height, one interface, or two interfaces"),
    }
}
