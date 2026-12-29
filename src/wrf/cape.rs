use rayon::ThreadPool;

use super::equivalent_potential_temperature::{
    VAPOR_TO_DRY_AIR_MASS_RATIO, condensation_temperature, theta_e, vapor_pressure,
};
use super::missing::mask_field;
use super::parallel;
use super::precision::round_input;
use super::psadiabatic::{AdiabaticTable, MissingTemperature};
use super::temperature::{DRY_AIR_EXPONENT, temperature_kelvin};

const GRAVITY: f64 = 9.81;
const DRY_HEAT_CAPACITY: f64 = 1004.5;
const MOIST_HEAT_CAPACITY_FACTOR: f64 = 0.887;
const DRY_AIR_GAS_CONSTANT: f64 = 287.0;

#[derive(Default)]
pub(super) struct CapeFields<T> {
    pub theta: T,
    pub pressure: T,
    pub base_pressure: T,
    pub vapor: T,
    pub geopotential: T,
    pub base_geopotential: T,
    pub terrain: T,
    pub surface_pressure_pa: T,
}

impl CapeFields<Vec<f64>> {
    pub(super) fn with_missing(mut self, missing: CapeFields<Vec<f64>>) -> Self {
        for (values, sentinels) in [
            (&mut self.theta, missing.theta),
            (&mut self.pressure, missing.pressure),
            (&mut self.base_pressure, missing.base_pressure),
            (&mut self.vapor, missing.vapor),
            (&mut self.geopotential, missing.geopotential),
            (&mut self.base_geopotential, missing.base_geopotential),
            (&mut self.terrain, missing.terrain),
            (&mut self.surface_pressure_pa, missing.surface_pressure_pa),
        ] {
            mask_field(values, &sentinels);
        }
        self
    }
}

pub(super) struct CapeState<'a> {
    pub theta: &'a [f64],
    pub pressure: &'a [f64],
    pub base_pressure: &'a [f64],
    pub vapor: &'a [f64],
    pub geopotential: &'a [f64],
    pub base_geopotential: &'a [f64],
    pub terrain: f64,
    pub surface_pressure_pa: f64,
}

pub(super) struct PressureEndpoint {
    pub pressure: f64,
    pub base_pressure: f64,
}

pub(super) struct PressureEndpoints {
    pub first: PressureEndpoint,
    pub last: PressureEndpoint,
}

#[derive(Clone, Copy)]
pub(super) struct StatePrecision {
    pub pressure_f32: bool,
    pub geopotential_f32: bool,
}

pub(super) struct CapeStateBlock {
    fields: CapeFields<Vec<f64>>,
    levels: usize,
    precision: StatePrecision,
    reverse_levels: bool,
}

impl CapeStateBlock {
    pub(super) fn new(
        fields: CapeFields<Vec<f64>>,
        first_column_endpoints: PressureEndpoints,
        levels: usize,
        precision: StatePrecision,
    ) -> Self {
        let full_pressure = |endpoint: PressureEndpoint| {
            round_input(
                endpoint.pressure + endpoint.base_pressure,
                precision.pressure_f32,
            )
        };
        let first = full_pressure(first_column_endpoints.first);
        let last = full_pressure(first_column_endpoints.last);
        Self {
            fields,
            levels,
            precision,
            reverse_levels: first > last,
        }
    }

    pub(super) fn calculate(
        &self,
        table: &AdiabaticTable,
        missing: f64,
        three_dimensional: bool,
        pool: Option<&ThreadPool>,
    ) -> Result<Vec<f64>, MissingTemperature> {
        let columns = self.fields.terrain.len();
        if three_dimensional {
            collect_products(columns, pool, |index| {
                self.state_at(index)
                    .calculate_3d(self.precision, self.reverse_levels, table, missing)
                    .map(|values| values.into_iter().flatten())
            })
        } else {
            collect_products(columns, pool, |index| {
                self.state_at(index).calculate_2d(
                    self.precision,
                    self.reverse_levels,
                    table,
                    missing,
                )
            })
        }
    }

    fn state_at(&self, index: usize) -> CapeState<'_> {
        let fields = &self.fields;
        let mass = index * self.levels..(index + 1) * self.levels;
        let staggered_levels = self.levels + 1;
        let staggered = index * staggered_levels..(index + 1) * staggered_levels;
        CapeState {
            theta: &fields.theta[mass.clone()],
            pressure: &fields.pressure[mass.clone()],
            base_pressure: &fields.base_pressure[mass.clone()],
            vapor: &fields.vapor[mass],
            geopotential: &fields.geopotential[staggered.clone()],
            base_geopotential: &fields.base_geopotential[staggered],
            terrain: fields.terrain[index],
            surface_pressure_pa: fields.surface_pressure_pa[index],
        }
    }
}

pub(super) fn collect_products<Products>(
    columns: usize,
    pool: Option<&ThreadPool>,
    calculate: impl Fn(usize) -> Result<Products, MissingTemperature> + Sync + Send,
) -> Result<Vec<f64>, MissingTemperature>
where
    Products: IntoIterator<Item = f64> + Send,
{
    let mut results = Vec::with_capacity(columns);
    results.resize_with(columns, || None);
    parallel::fill(&mut results, pool, |index| Some(calculate(index)));
    // Report the first failing column in logical order, regardless of worker scheduling.
    let columns = results
        .into_iter()
        .map(|value| value.expect("each CAPE column was computed"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(columns.into_iter().flatten().collect())
}

impl CapeState<'_> {
    pub(super) fn calculate_3d(
        &self,
        precision: StatePrecision,
        reverse_levels: bool,
        table: &AdiabaticTable,
        missing: f64,
    ) -> Result<Vec<[f64; 2]>, MissingTemperature> {
        let Some([pressure, temperature, vapor, height]) = self.prepare(precision, reverse_levels)
        else {
            return Ok(vec![[f64::NAN; 2]; self.theta.len()]);
        };
        let mut products =
            CapeColumn::new(&pressure, &temperature, &vapor, &height).calculate(table, missing)?;
        if reverse_levels {
            products.reverse();
        }
        for product in products.iter_mut().flatten() {
            *product = mask_product(*product, missing);
        }
        Ok(products)
    }

    pub(super) fn calculate_2d(
        &self,
        precision: StatePrecision,
        reverse_levels: bool,
        table: &AdiabaticTable,
        missing: f64,
    ) -> Result<[f64; 4], MissingTemperature> {
        if !self.terrain.is_finite() || !self.surface_pressure_pa.is_finite() {
            return Ok([f64::NAN; 4]);
        }
        let Some([pressure, temperature, vapor, height]) = self.prepare(precision, reverse_levels)
        else {
            return Ok([f64::NAN; 4]);
        };
        let products = CapeColumn::new(&pressure, &temperature, &vapor, &height).calculate_2d(
            self.terrain,
            0.01 * self.surface_pressure_pa,
            table,
            missing,
        )?;
        Ok(products.map(|value| mask_product(value, missing)))
    }

    fn prepare(&self, precision: StatePrecision, reverse_levels: bool) -> Option<[Vec<f64>; 4]> {
        if [
            self.theta,
            self.pressure,
            self.base_pressure,
            self.vapor,
            self.geopotential,
            self.base_geopotential,
        ]
        .into_iter()
        .flatten()
        .any(|value| !value.is_finite())
        {
            return None;
        }
        let mut height = Vec::with_capacity(self.theta.len());
        let mut full_pressure = Vec::with_capacity(self.theta.len());
        let mut temperature = Vec::with_capacity(self.theta.len());
        let mut mixing_ratio = Vec::with_capacity(self.theta.len());
        let geopotential = |k: usize| {
            round_input(
                self.geopotential[k] + self.base_geopotential[k],
                precision.geopotential_f32,
            )
        };
        for index in 0..self.theta.len() {
            let k = if reverse_levels {
                self.theta.len() - 1 - index
            } else {
                index
            };
            let full_p = round_input(
                self.pressure[k] + self.base_pressure[k],
                precision.pressure_f32,
            );
            // The frozen file path promotes CAPE's perturbation theta before adding 300 K.
            let full_theta = self.theta[k] + 300.0;
            full_pressure.push(0.01 * full_p);
            temperature.push(round_input(
                temperature_kelvin(full_p, full_theta),
                precision.pressure_f32,
            ));
            mixing_ratio.push(self.vapor[k]);
            let level_sum = round_input(
                geopotential(k) + geopotential(k + 1),
                precision.geopotential_f32,
            );
            height.push((0.5 * level_sum) / GRAVITY);
        }
        Some([full_pressure, temperature, mixing_ratio, height])
    }
}

fn mask_product(value: f64, missing: f64) -> f64 {
    if value == missing
        || (missing.is_finite() && (value - missing).abs() <= 1e-8 + 1e-5 * missing.abs())
    {
        f64::NAN
    } else {
        value
    }
}

pub(super) struct CapeColumn<'a> {
    pressure: &'a [f64],
    temperature: &'a [f64],
    vapor: &'a [f64],
    height: &'a [f64],
}

#[derive(Clone, Copy)]
struct LiftPoint {
    height: f64,
    buoyancy: f64,
    energy: f64,
}

impl<'a> CapeColumn<'a> {
    pub(super) fn new(
        pressure: &'a [f64],
        temperature: &'a [f64],
        vapor: &'a [f64],
        height: &'a [f64],
    ) -> Self {
        Self {
            pressure,
            temperature,
            vapor,
            height,
        }
    }

    pub(super) fn calculate(
        &self,
        table: &AdiabaticTable,
        missing: f64,
    ) -> Result<Vec<[f64; 2]>, MissingTemperature> {
        let levels = self.pressure.len();
        let mut ascent = Vec::with_capacity(2 * levels + 1);
        let mut result = Vec::with_capacity(levels);
        result.push([0.0, 0.0]);
        for starting_level in 1..levels {
            ascent.clear();
            result.push(self.lift(starting_level, table, missing, &mut ascent)?);
        }
        Ok(result)
    }

    pub(super) fn calculate_2d(
        &self,
        terrain: f64,
        surface_pressure: f64,
        table: &AdiabaticTable,
        missing: f64,
    ) -> Result<[f64; 4], MissingTemperature> {
        let start = self.most_unstable_level(terrain);
        let (temperature, vapor) = self.average_parcel(start, surface_pressure);
        let pressure = self.pressure[start];
        let height = self.height[start];
        let lcl_temperature =
            condensation_temperature(temperature, vapor_pressure(vapor, pressure).max(1e-20));
        let theta = theta_e(vapor, temperature, pressure, lcl_temperature);
        let lcl_height = height + (temperature - lcl_temperature) / dry_lapse_rate(vapor);
        let mut ascent = Vec::with_capacity(2 * (start + 1) + 1);
        let mut lcl = (height >= lcl_height).then_some(0);
        for k in (0..=start).rev() {
            let environment_height = self.height[k];
            let crosses_lcl = environment_height >= lcl_height && lcl.is_none() && k < start;
            let (lift_height, parcel, environment) = if environment_height < lcl_height {
                // Fortran uses the selected level's original temperature and moisture
                // for dry ascent. The averaged parcel sets the LCL and moist adiabat.
                let vapor = self.vapor[start];
                let lifted = (-dry_lapse_rate(vapor))
                    .mul_add(environment_height - height, self.temperature[start]);
                (
                    environment_height,
                    virtual_temperature(lifted, vapor),
                    self.environment(k),
                )
            } else if crosses_lcl {
                (
                    lcl_height,
                    virtual_temperature(lcl_temperature, self.vapor[start]),
                    self.environment_at_lcl(k, lcl_height),
                )
            } else {
                let lifted = table.temperature(theta, self.pressure[k])?;
                let saturation_pressure =
                    6.112 * (17.67 * (lifted - 273.15) / (lifted - 29.65)).exp();
                let lifted_vapor = VAPOR_TO_DRY_AIR_MASS_RATIO * saturation_pressure
                    / (self.pressure[k] - saturation_pressure);
                (
                    environment_height,
                    virtual_temperature(lifted, lifted_vapor),
                    self.environment(k),
                )
            };
            add_level(
                &mut ascent,
                lift_height - height,
                GRAVITY * (parcel - environment) / environment,
            );
            if crosses_lcl {
                lcl = Some(ascent.len() - 1);
            }
        }
        Ok(surface_products(
            &ascent,
            lcl.unwrap_or(ascent.len() - 1),
            height,
            terrain,
            missing,
        ))
    }

    fn environment(&self, level: usize) -> f64 {
        virtual_temperature(self.temperature[level], self.vapor[level])
    }

    fn environment_at_lcl(&self, upper: usize, lcl_height: f64) -> f64 {
        let lower = upper + 1;
        let inverse_depth = 1.0 / (self.height[upper] - self.height[lower]);
        let lower_weight = (self.height[upper] - lcl_height) * inverse_depth;
        let upper_weight = (lcl_height - self.height[lower]) * inverse_depth;
        let interpolate =
            |field: &[f64]| lower_weight.mul_add(field[lower], upper_weight * field[upper]);
        virtual_temperature(interpolate(self.temperature), interpolate(self.vapor))
    }

    fn most_unstable_level(&self, terrain: f64) -> usize {
        let mut start = self.pressure.len() - 1;
        let mut maximum = -1.0;
        for k in 0..self.pressure.len() {
            if self.height[k] - terrain < 3000.0 {
                let vapor = self.vapor[k].max(1e-15);
                let temperature = self.temperature[k];
                let pressure = self.pressure[k];
                let lcl = condensation_temperature(temperature, vapor_pressure(vapor, pressure));
                let theta = theta_e(vapor, temperature, pressure, lcl);
                if theta > maximum {
                    maximum = theta;
                    start = k;
                }
            }
        }
        start
    }

    fn average_parcel(&self, start: usize, surface_pressure: f64) -> (f64, f64) {
        let pressure = self.pressure[start];
        let depth = 500.0 * pressure * GRAVITY / (DRY_AIR_GAS_CONSTANT * self.environment(start));
        let bottom = 0.5_f64.mul_add(depth, pressure).min(surface_pressure);
        let top = bottom - depth;
        let mut vapor = 0.0;
        let mut theta = 0.0;
        let mut layers = 0.0;
        let mut lower_edge = surface_pressure;
        for k in (1..self.pressure.len()).rev() {
            if lower_edge <= top {
                break;
            }
            let upper_edge = 0.5 * (self.pressure[k] + self.pressure[k - 1]);
            let overlap = lower_edge.min(bottom) - upper_edge.max(top);
            lower_edge = upper_edge;
            if overlap > 0.0 {
                let mix = self.vapor[k].max(1e-15);
                let potential =
                    self.temperature[k] * (1000.0 / self.pressure[k]).powf(moist_exponent(mix));
                vapor = mix.mul_add(overlap, vapor);
                theta = potential.mul_add(overlap, theta);
                layers += overlap;
            }
        }
        let temperature =
            (theta / layers) * (pressure / 1000.0).powf(moist_exponent(self.vapor[start]));
        (temperature, vapor / layers)
    }

    fn lift(
        &self,
        start: usize,
        table: &AdiabaticTable,
        missing: f64,
        ascent: &mut Vec<LiftPoint>,
    ) -> Result<[f64; 2], MissingTemperature> {
        let vapor = self.vapor[start];
        let pressure = self.pressure[start];
        let temperature = self.temperature[start];
        let initial_height = self.height[start];
        let lcl_temperature =
            condensation_temperature(temperature, vapor_pressure(vapor, pressure).max(1e-20));
        let theta = theta_e(vapor, temperature, pressure, lcl_temperature);
        let heat_capacity_scale = MOIST_HEAT_CAPACITY_FACTOR.mul_add(vapor, 1.0);
        let lcl_height = initial_height
            + (temperature - lcl_temperature)
                / ((GRAVITY / DRY_HEAT_CAPACITY) * heat_capacity_scale);
        let dry_lapse = GRAVITY / (DRY_HEAT_CAPACITY * heat_capacity_scale);
        let mut lcl = (initial_height >= lcl_height).then_some(0);

        for k in (0..=start).rev() {
            let height = self.height[k];
            let at_lcl = height >= lcl_height && lcl.is_none();
            let (lift_height, parcel, environment) = if height < lcl_height {
                let lifted = (-dry_lapse).mul_add(height - initial_height, temperature);
                (
                    height,
                    virtual_temperature(lifted, vapor),
                    virtual_temperature(self.temperature[k], self.vapor[k]),
                )
            } else if at_lcl {
                let inverse_depth = 1.0 / (height - self.height[k + 1]);
                let lower_weight = (height - lcl_height) * inverse_depth;
                let upper_weight = (lcl_height - self.height[k + 1]) * inverse_depth;
                let environmental_temperature = lower_weight
                    .mul_add(self.temperature[k + 1], upper_weight * self.temperature[k]);
                let environmental_vapor =
                    lower_weight.mul_add(self.vapor[k + 1], upper_weight * self.vapor[k]);
                (
                    lcl_height,
                    virtual_temperature(lcl_temperature, vapor),
                    virtual_temperature(environmental_temperature, environmental_vapor),
                )
            } else {
                let lifted = table.temperature(theta, self.pressure[k])?;
                let saturation_pressure =
                    6.112 * (17.67 * (lifted - 273.15) / (lifted - 29.65)).exp();
                let lifted_vapor = VAPOR_TO_DRY_AIR_MASS_RATIO * saturation_pressure
                    / (self.pressure[k] - saturation_pressure);
                (
                    height,
                    virtual_temperature(lifted, lifted_vapor),
                    virtual_temperature(self.temperature[k], self.vapor[k]),
                )
            };
            add_level(
                ascent,
                lift_height - initial_height,
                GRAVITY * (parcel - environment) / environment,
            );
            // The reference advances to the next model level after inserting the LCL.
            if at_lcl {
                lcl = Some(ascent.len() - 1);
            }
        }

        let lcl = lcl.unwrap_or(ascent.len() - 1);
        let Some(equilibrium) = (lcl..ascent.len()).rfind(|&index| ascent[index].buoyancy >= 0.0)
        else {
            return Ok([missing, missing]);
        };
        let minimum_energy = ascent[lcl..=equilibrium]
            .iter()
            .fold(9e9_f64, |minimum, point| minimum.min(point.energy));
        let cape = (ascent[equilibrium].energy - minimum_energy).max(0.1);
        let cin = if cape < 100.0 {
            missing
        } else {
            (-minimum_energy).max(0.1)
        };
        Ok([cape, cin])
    }
}

fn moist_exponent(vapor: f64) -> f64 {
    DRY_AIR_EXPONENT * (0.608_f64 - MOIST_HEAT_CAPACITY_FACTOR).mul_add(vapor, 1.0)
}

fn dry_lapse_rate(vapor: f64) -> f64 {
    GRAVITY / (DRY_HEAT_CAPACITY * MOIST_HEAT_CAPACITY_FACTOR.mul_add(vapor, 1.0))
}

fn surface_products(
    ascent: &[LiftPoint],
    lcl: usize,
    start_height: f64,
    terrain: f64,
    missing: f64,
) -> [f64; 4] {
    let height_agl = |level: usize| ascent[level].height + start_height - terrain;
    let Some(el) = (lcl..ascent.len()).rfind(|&index| ascent[index].buoyancy >= 0.0) else {
        return [
            missing,
            missing,
            height_agl(lcl),
            height_agl(ascent.len() - 1),
        ];
    };
    let mut lfc = ascent.len() - 1;
    let mut minimum = 9e9_f64;
    for (index, point) in ascent.iter().enumerate().take(el + 1).skip(lcl) {
        if point.energy < minimum {
            minimum = point.energy;
            lfc = index;
        }
    }
    let cape = (ascent[el].energy - minimum).max(0.1);
    let cin = if cape < 100.0 {
        missing
    } else {
        (-minimum).max(0.1)
    };
    [cape, cin, height_agl(lcl), height_agl(lfc)]
}

fn virtual_temperature(temperature: f64, vapor: f64) -> f64 {
    temperature * (VAPOR_TO_DRY_AIR_MASS_RATIO + vapor)
        / (VAPOR_TO_DRY_AIR_MASS_RATIO * (1.0 + vapor))
}

fn add_level(ascent: &mut Vec<LiftPoint>, height: f64, buoyancy: f64) {
    if let Some(previous) = ascent.last().copied()
        && buoyancy * previous.buoyancy < 0.0
    {
        let fraction = previous.buoyancy / (previous.buoyancy - buoyancy);
        let crossing = fraction.mul_add(height - previous.height, previous.height);
        add_point(ascent, crossing, 0.0);
    }
    add_point(ascent, height, buoyancy);
}

fn add_point(ascent: &mut Vec<LiftPoint>, height: f64, buoyancy: f64) {
    let energy = ascent.last().map_or(0.0, |previous| {
        let depth = 0.5 * (height - previous.height);
        depth.mul_add(previous.buoyancy + buoyancy, previous.energy)
    });
    ascent.push(LiftPoint {
        height,
        buoyancy,
        energy,
    });
}
