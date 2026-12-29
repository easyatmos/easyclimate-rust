use std::cmp::Ordering;

use super::geopotential::GRAVITY;
use super::precision::round_input;
use super::temperature::temperature_kelvin;

const DRY_AIR_GAS_CONSTANT: f64 = 287.0;
const LAPSE_RATE: f64 = 0.0065;
const PRESSURE_OFFSET_PA: f64 = 10_000.0;
const WARM_THRESHOLD_K: f64 = 273.16 + 17.5;
const VIRTUAL_TEMPERATURE_FACTOR: f64 = 0.608;
const EXTRAPOLATION_EXPONENT: f64 = LAPSE_RATE * DRY_AIR_GAS_CONSTANT / GRAVITY;
// The Fortran default-real literal is rounded before promotion.
const HPA_FACTOR: f64 = 0.01_f32 as f64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ColumnError {
    MissingLevel(f64),
    CollapsedBracket,
}

pub(super) struct SeaLevelPressure<'a> {
    height: &'a [f64],
    temperature: &'a [f64],
    pressure: &'a [f64],
    vapor: &'a [f64],
    plane: usize,
    levels: usize,
}

impl<'a> SeaLevelPressure<'a> {
    pub(super) fn new(
        height: &'a [f64],
        temperature: &'a [f64],
        pressure: &'a [f64],
        vapor: &'a [f64],
        plane: usize,
        levels: usize,
    ) -> Self {
        Self {
            height,
            temperature,
            pressure,
            vapor,
            plane,
            levels,
        }
    }

    pub(super) fn at_with_missing(&self, column: usize) -> Result<f64, ColumnError> {
        let missing = (0..self.levels).any(|level| {
            let index = level * self.plane + column;
            self.height[index].is_nan()
                || self.temperature[index].is_nan()
                || self.pressure[index].is_nan()
                || self.vapor[index].is_nan()
        });
        if missing {
            return Ok(f64::NAN);
        }
        self.at(column)
    }

    pub(super) fn at(&self, column: usize) -> Result<f64, ColumnError> {
        let index = |level| level * self.plane + column;
        let surface_pressure = self.pressure[column];
        let target_pressure = surface_pressure - PRESSURE_OFFSET_PA;
        let level = (1..self.levels)
            .find(|&k| self.pressure[index(k)] < target_pressure)
            .ok_or(ColumnError::MissingLevel(surface_pressure / 100.0))?;
        let lower = index(level - 1);
        let upper = index(level.min(self.levels - 2));
        if lower == upper {
            return Err(ColumnError::CollapsedBracket);
        }

        let upper_pressure = self.pressure[upper];
        let target_log = (target_pressure / upper_pressure).ln();
        let layer_log = (self.pressure[lower] / upper_pressure).ln();

        let upper_temperature =
            self.temperature[upper] * self.vapor[upper].mul_add(VIRTUAL_TEMPERATURE_FACTOR, 1.0);
        let lower_factor = self.vapor[lower].mul_add(VIRTUAL_TEMPERATURE_FACTOR, 1.0);
        let temperature_delta = (-self.temperature[lower]).mul_add(lower_factor, upper_temperature);
        let target_temperature =
            (-(temperature_delta * target_log)).mul_add(layer_log, upper_temperature);

        let upper_height = self.height[upper];
        let target_height = (-layer_log).mul_add(
            (upper_height - self.height[lower]) * target_log,
            upper_height,
        );
        let surface_temperature =
            target_temperature * (surface_pressure / target_pressure).powf(EXTRAPOLATION_EXPONENT);
        let sea_temperature = target_height.mul_add(LAPSE_RATE, target_temperature);
        let sea_temperature = correct_sea_temperature(sea_temperature, surface_temperature);
        let exponent = (2.0 * GRAVITY * self.height[column])
            / (DRY_AIR_GAS_CONSTANT * (sea_temperature + surface_temperature));
        Ok(HPA_FACTOR * (surface_pressure * exponent.exp()))
    }
}

fn correct_sea_temperature(sea_temperature: f64, surface_temperature: f64) -> f64 {
    if surface_temperature <= WARM_THRESHOLD_K
        && sea_temperature.partial_cmp(&WARM_THRESHOLD_K) != Some(Ordering::Less)
    {
        return WARM_THRESHOLD_K;
    }
    let delta = surface_temperature - WARM_THRESHOLD_K;
    (-0.005_f64).mul_add(delta * delta, WARM_THRESHOLD_K)
}

pub(super) fn first_error(results: &[Result<f64, ColumnError>]) -> Option<(usize, ColumnError)> {
    // The missing-level scan precedes bracket validation in the reference.
    results
        .iter()
        .enumerate()
        .filter_map(|(index, result)| result.err().map(|error| (index, error)))
        .min_by_key(|(_, error)| matches!(error, ColumnError::CollapsedBracket))
}

pub(super) fn slp_error_message(index: usize, nx: usize, error: ColumnError) -> String {
    let (i, j) = (index % nx + 1, index / nx + 1);
    match error {
        ColumnError::MissingLevel(hpa) => {
            format!("Error in finding 100 hPa up.  i= {i} j= {j} sfc_p= {hpa}")
        }
        ColumnError::CollapsedBracket => format!("Error trapping levels at i= {i} j= {j}"),
    }
}

pub(super) fn prepare_slp_state(
    [theta, p, pb, vapor, ph, phb]: [&[f64]; 6],
    plane: usize,
    [theta_f32, pressure_f32, geopotential_f32]: [bool; 3],
) -> [Vec<f64>; 4] {
    let pressure: Vec<_> = p
        .iter()
        .zip(pb)
        .map(|(p, pb)| round_input(p + pb, pressure_f32))
        .collect();
    let temperature = theta
        .iter()
        .zip(&pressure)
        .map(|(theta, &pressure)| {
            let theta = round_input(theta + 300.0, theta_f32);
            round_input(temperature_kelvin(pressure, theta), pressure_f32)
        })
        .collect();
    let interface_height: Vec<_> = ph
        .iter()
        .zip(phb)
        .map(|(ph, phb)| round_input(ph + phb, geopotential_f32) / GRAVITY)
        .collect();
    let height = interface_height
        .iter()
        .zip(&interface_height[plane..])
        .map(|(lower, upper)| 0.5 * (lower + upper))
        .collect();
    let vapor = vapor
        .iter()
        .map(|&vapor| if vapor < 0.0 { 0.0 } else { vapor })
        .collect();
    [height, temperature, pressure, vapor]
}
