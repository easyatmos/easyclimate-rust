use std::sync::OnceLock;

use netcdf_reader::{NcFile, NcType};

use super::temperature::DRY_AIR_EXPONENT;

const LEVELS: usize = 150;
const FIELD_WIDTH: usize = 15;
const TABLE_VALUES: usize = LEVELS * (LEVELS + 2);

#[derive(Clone)]
pub(super) struct AdiabaticTable {
    theta: Vec<f64>,
    pressure: Vec<f64>,
    temperature: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MissingTemperature {
    pub(super) pressure: f64,
    pub(super) theta: f64,
}

impl AdiabaticTable {
    pub(super) fn bundled() -> Result<&'static Self, &'static str> {
        static TABLE: OnceLock<Result<AdiabaticTable, String>> = OnceLock::new();
        TABLE
            .get_or_init(|| Self::from_netcdf(include_bytes!("data/psadilookup.nc")))
            .as_ref()
            .map_err(String::as_str)
    }

    pub(super) fn from_netcdf(bytes: &[u8]) -> Result<Self, String> {
        let file = NcFile::from_bytes(bytes).map_err(|error| error.to_string())?;
        let read = |name: &str, dimensions: &[&str], len: usize| {
            let variable = file.variable(name).map_err(|error| error.to_string())?;
            let dims = variable.dimensions();
            if variable.dtype() != &NcType::Double
                || dims
                    .iter()
                    .map(|dim| dim.name.as_str())
                    .ne(dimensions.iter().copied())
                || dims.iter().any(|dim| dim.size != LEVELS as u64)
            {
                return Err(format!("Unexpected CAPE NetCDF lookup variable {name}"));
            }
            let mut values = vec![0.0; len];
            file.read_variable_into(name, &mut values)
                .map_err(|error| error.to_string())?;
            Ok(values)
        };
        Ok(Self {
            theta: read("theta_e", &["theta_e"], LEVELS)?,
            pressure: read("pressure", &["pressure"], LEVELS)?,
            temperature: read("temperature", &["theta_e", "pressure"], LEVELS * LEVELS)?,
        })
    }

    #[cfg_attr(test, allow(dead_code))]
    pub(super) fn into_arrays(self) -> [Vec<f64>; 3] {
        [self.theta, self.pressure, self.temperature]
    }

    pub(super) fn parse(text: &str) -> Result<Self, &'static str> {
        let mut records = text.lines().skip(14);
        let dimensions: Vec<_> = records
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        if dimensions.len() != 2 || dimensions.iter().any(|size| size.parse() != Ok(LEVELS)) {
            return Err("Number of pressure or theta_e levels in lookup table file not 150");
        }
        let mut values = Vec::with_capacity(TABLE_VALUES);
        for field in records.flat_map(|record| record.as_bytes().chunks(FIELD_WIDTH)) {
            let field = std::str::from_utf8(field).map_err(|_| "Invalid CAPE lookup value")?;
            let value = field.trim();
            let parsed = if value.contains(['D', 'd']) {
                value.replace(['D', 'd'], "E").parse()
            } else {
                value.parse()
            };
            values.push(parsed.map_err(|_| "Invalid CAPE lookup value")?);
            if values.len() == TABLE_VALUES {
                let temperature = values.split_off(LEVELS * 2);
                let pressure = values.split_off(LEVELS);
                return Ok(Self {
                    theta: values,
                    pressure,
                    temperature,
                });
            }
        }
        Err("Incomplete CAPE lookup table")
    }

    pub(super) fn temperature(&self, theta: f64, pressure: f64) -> Result<f64, MissingTemperature> {
        if pressure <= self.pressure[LEVELS - 1] {
            return Ok(theta * (pressure / 1000.0).powf(DRY_AIR_EXPONENT));
        }

        let jt = lower_index(|index| theta >= self.theta[index]);
        let ip = lower_index(|index| pressure <= self.pressure[index]);
        let lower_theta = jt * LEVELS + ip;
        let higher_theta = lower_theta + LEVELS;
        let a = self.temperature[lower_theta];
        let b = self.temperature[lower_theta + 1];
        let c = self.temperature[higher_theta];
        let d = self.temperature[higher_theta + 1];
        if [a, b, c, d].iter().any(|&temperature| temperature > 1e9) {
            return Err(MissingTemperature { pressure, theta });
        }

        let theta_fraction = (theta - self.theta[jt]) / (self.theta[jt + 1] - self.theta[jt]);
        let pressure_fraction =
            (self.pressure[ip] - pressure) / (self.pressure[ip] - self.pressure[ip + 1]);
        let other_theta = 1.0 - theta_fraction;
        let other_pressure = 1.0 - pressure_fraction;
        let lower =
            (other_pressure * other_theta).mul_add(a, (pressure_fraction * other_theta) * b);
        let with_higher_theta = (other_pressure * theta_fraction).mul_add(c, lower);
        Ok((pressure_fraction * theta_fraction).mul_add(d, with_higher_theta))
    }
}

fn lower_index(in_lower_half: impl Fn(usize) -> bool) -> usize {
    // The reference search starts at 1 and 149 in Fortran indexing.
    let mut low = 0;
    let mut high = LEVELS - 2;
    while high - low > 1 {
        let middle = (low + high) / 2;
        if in_lower_half(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}
