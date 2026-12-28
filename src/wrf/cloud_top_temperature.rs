use super::equivalent_potential_temperature::TemperatureUnit;
use super::precision::round_input;
use super::temperature::temperature_kelvin;

const GRAVITY: f64 = 9.81;
const FREEZING_K: f64 = 273.15;
const WATER_ABSORPTION: f64 = 0.145;
const ICE_ABSORPTION: f64 = 0.272;

/// Cloud profiles are ordered from the surface to the model top.
pub(super) struct CloudColumn<'a> {
    pub pressure: &'a [f64],
    pub temperature: &'a [f64],
    pub liquid: &'a [f64],
    pub ice: Option<&'a [f64]>,
}

impl CloudColumn<'_> {
    pub(super) fn celsius(
        &self,
        surface_pressure: f64,
        fill_nocloud: bool,
        optical_threshold: f64,
        missing: f64,
    ) -> f64 {
        let Some(cloud_pressure) =
            self.cloud_pressure(surface_pressure, fill_nocloud, optical_threshold)
        else {
            return missing;
        };
        for lower in (0..self.pressure.len() - 1).rev() {
            let upper = lower + 1;
            if self.pressure[upper] <= cloud_pressure && cloud_pressure <= self.pressure[lower] {
                let fraction = (cloud_pressure - self.pressure[upper])
                    / (self.pressure[lower] - self.pressure[upper]);
                let difference = self.temperature[lower] - self.temperature[upper];
                return self.temperature[upper] + fraction.mul_add(difference, -FREEZING_K);
            }
        }
        missing
    }

    fn cloud_pressure(
        &self,
        surface_pressure: f64,
        fill_nocloud: bool,
        optical_threshold: f64,
    ) -> Option<f64> {
        let top = self.pressure.len() - 1;
        if top == 0 {
            return None;
        }
        let mut above = 0.0;
        let mut upper = self.half_level_pressure(top);
        for level in (0..top).rev() {
            let lower = if level == 0 {
                surface_pressure
            } else {
                self.half_level_pressure(level)
            };
            let pressure_step = lower - upper;
            let below = above + self.absorption(level) * (100.0 * pressure_step) / GRAVITY;
            if below < optical_threshold {
                upper = lower;
                above = below;
                continue;
            }
            // The frozen kernel always interpolates to unit optical depth.
            let fraction = (1.0 - above) / (below - above);
            return Some(
                fraction
                    .mul_add(pressure_step, upper)
                    .max(self.pressure[top])
                    .min(self.pressure[0]),
            );
        }
        (!fill_nocloud).then_some(self.pressure[0])
    }

    fn absorption(&self, level: usize) -> f64 {
        let liquid = self.liquid[level];
        match self.ice {
            Some(ice) => liquid.mul_add(WATER_ABSORPTION, ICE_ABSORPTION * ice[level]),
            None if self.temperature[level] < FREEZING_K => ICE_ABSORPTION * liquid,
            None => WATER_ABSORPTION * liquid,
        }
    }

    fn half_level_pressure(&self, level: usize) -> f64 {
        0.5 * (self.pressure[level] + self.pressure[level - 1])
    }
}

pub(super) struct CloudState<'a> {
    pub mass: [&'a [f64]; 5],
    pub ice: Option<&'a [f64]>,
    pub geopotential: [&'a [f64]; 2],
    pub terrain: f64,
}

#[derive(Clone, Copy)]
pub(super) struct CloudOptions {
    pub fill_nocloud: bool,
    pub optical_threshold: f64,
    pub missing: f64,
    pub unit: TemperatureUnit,
    pub theta_f32: bool,
    pub pressure_f32: bool,
    pub geopotential_f32: bool,
}

impl CloudState<'_> {
    pub(super) fn temperature(&self, missing: &[Vec<f64>; 9], options: CloudOptions) -> f64 {
        let valid = self
            .mass
            .into_iter()
            .chain(self.geopotential)
            .chain([
                std::slice::from_ref(&self.terrain),
                self.ice.unwrap_or_default(),
            ])
            .zip(missing)
            .all(|(values, sentinels)| {
                values
                    .iter()
                    .all(|value| value.is_finite() && !sentinels.contains(value))
            });
        if !valid {
            return f64::NAN;
        }
        let [theta, pressure, base_pressure, vapor, liquid] = self.mass;
        let mut pressures = Vec::with_capacity(theta.len());
        let mut temperatures = Vec::with_capacity(theta.len());
        for level in 0..theta.len() {
            let pressure =
                round_input(pressure[level] + base_pressure[level], options.pressure_f32);
            pressures.push(pressure * 0.01);
            // The labeled legacy path caches T as an ndarray before adding 300 K.
            let theta = round_input(theta[level] + 300.0, options.theta_f32);
            temperatures.push(round_input(
                temperature_kelvin(pressure, theta),
                options.pressure_f32,
            ));
        }

        let liquid: Vec<_> = liquid.iter().map(|value| value * 1000.0).collect();
        let ice: Option<Vec<_>> = self
            .ice
            .map(|ice| ice.iter().map(|value| value * 1000.0).collect());
        let column = CloudColumn {
            pressure: &pressures,
            temperature: &temperatures,
            liquid: &liquid,
            ice: ice.as_deref(),
        };
        let surface_pressure = surface_pressure(
            pressures[0],
            temperatures[0],
            vapor[0] * 1000.0,
            self.top_height(options.geopotential_f32) - self.terrain,
        );
        let celsius = column.celsius(
            surface_pressure,
            options.fill_nocloud,
            options.optical_threshold,
            options.missing,
        );
        options.convert(celsius)
    }

    fn top_height(&self, single_precision: bool) -> f64 {
        let [ph, phb] = self.geopotential;
        let level = ph.len() - 1;
        let upper = round_input(ph[level] + phb[level], single_precision);
        let lower = round_input(ph[level - 1] + phb[level - 1], single_precision);
        (0.5 * round_input(lower + upper, single_precision)) / GRAVITY
    }
}

pub(super) fn surface_pressure(pressure: f64, temperature: f64, vapor: f64, height: f64) -> f64 {
    const EPSILON: f64 = 0.622;
    const LAPSE_RATE: f64 = 0.0065;
    const EXPONENT: f64 = -GRAVITY / (287.0 * LAPSE_RATE);
    let numerator = vapor.mul_add(0.001, EPSILON);
    let denominator = EPSILON * vapor.mul_add(0.001, 1.0);
    let virtual_temperature = temperature * numerator / denominator;
    let ratio = virtual_temperature / height.mul_add(LAPSE_RATE, virtual_temperature);
    pressure * ratio.powf(EXPONENT)
}

impl CloudOptions {
    fn convert(self, celsius: f64) -> f64 {
        if celsius == self.missing
            || (self.missing.is_finite()
                && (celsius - self.missing).abs() <= 1e-8 + 1e-5 * self.missing.abs())
        {
            return f64::NAN;
        }
        match self.unit {
            TemperatureUnit::Celsius => celsius,
            TemperatureUnit::Kelvin => celsius + FREEZING_K,
            TemperatureUnit::Fahrenheit => {
                let kelvin = celsius + FREEZING_K;
                1.8 * (kelvin - FREEZING_K) + 32.0
            }
        }
    }
}
