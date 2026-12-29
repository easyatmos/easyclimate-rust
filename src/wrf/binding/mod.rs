mod cape;
mod clouds;
mod field_arithmetic;
mod geopotential;
mod interpolation;
mod missing;
mod pressure;
mod projection;
mod thermodynamics;
mod vorticity;
mod wind;

use crate::wrf::equivalent_potential_temperature::TemperatureUnit;
use crate::wrf::missing::mask_inputs;
use numpy::{PyArrayDescrMethods, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    cape::register(module)?;
    clouds::register(module)?;
    field_arithmetic::register(module)?;
    geopotential::register(module)?;
    missing::register(module)?;
    interpolation::register(module)?;
    pressure::register(module)?;
    projection::register(module)?;
    thermodynamics::register(module)?;
    vorticity::register(module)?;
    wind::register(module)
}

fn validate_layout(arrays: &[&Bound<'_, PyUntypedArray>]) -> PyResult<()> {
    for array in arrays {
        if !array.is_aligned() || array.dtype().is_native_byteorder() != Some(true) {
            return Err(PyValueError::new_err(
                "WRF arrays must be aligned and have native byte order",
            ));
        }
    }
    Ok(())
}

fn fortran_snapshot(array: &PyReadonlyArray3<'_, f64>) -> Vec<f64> {
    array.as_array().reversed_axes().iter().copied().collect()
}

fn temperature_unit(unit: &str) -> PyResult<TemperatureUnit> {
    match unit {
        "k" => Ok(TemperatureUnit::Kelvin),
        "c" => Ok(TemperatureUnit::Celsius),
        "f" => Ok(TemperatureUnit::Fahrenheit),
        _ => Err(PyValueError::new_err("invalid WRF temperature unit")),
    }
}
