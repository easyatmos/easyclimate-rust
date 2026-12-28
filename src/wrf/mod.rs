mod absolute_vorticity;
mod air_temperature;
mod binding;
mod cape;
mod cloud_fraction;
mod cloud_top_temperature;
mod cross_sections;
mod dewpoint;
mod equivalent_potential_temperature;
mod field_arithmetic;
mod geopotential;
mod interplevel;
mod lambert;
mod missing;
mod omega;
mod parallel;
mod potential_vorticity;
mod precipitable_water;
mod precision;
mod pressure;
mod psadiabatic;
mod radar_reflectivity;
mod relative_humidity;
mod sea_level_pressure;
mod smoothing;
mod storm_relative_helicity;
mod temperature;
mod updraft_helicity;
mod vertical_interpolation;
mod wet_bulb;
mod wind;

use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    binding::register(module)
}
