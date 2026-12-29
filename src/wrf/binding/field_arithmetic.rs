use super::validate_layout;
use crate::wrf::field_arithmetic::{half_field, paired_integer_sum};
use crate::wrf::missing::float_with_missing;
use numpy::ndarray::{ArrayD, IxDyn, Zip};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_half_field_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_paired_integer_sum, module)?)
}

#[pyfunction]
#[pyo3(signature = (fields, missing, factor, round_scale))]
fn wrf_half_field_block<'py>(
    py: Python<'py>,
    fields: Vec<PyReadonlyArrayDyn<'py, f64>>,
    missing: Vec<Vec<f64>>,
    factor: Option<f64>,
    round_scale: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if !matches!(fields.len(), 1 | 2 | 4)
        || fields.len() != missing.len()
        || (fields.len() == 4 && factor.is_some())
    {
        return Err(PyValueError::new_err(
            "invalid fields or scale for a half-precision calculation",
        ));
    }
    let shape = fields[0].shape().to_vec();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err(
            "sum inputs must have matching shapes",
        ));
    }
    let layouts: Vec<_> = fields.iter().map(|field| field.as_untyped()).collect();
    validate_layout(&layouts)?;
    let size = fields[0].len();
    let snapshots: Vec<_> = fields
        .iter()
        .map(|field| field.as_array().iter().copied().collect::<Vec<_>>())
        .collect();
    let output = py.detach(move || {
        (0..size)
            .map(|index| {
                let mut values = [0.0; 4];
                for ((slot, field), sentinels) in values.iter_mut().zip(&snapshots).zip(&missing) {
                    *slot = float_with_missing(field[index], sentinels);
                }
                half_field(&values[..snapshots.len()], factor, round_scale)
            })
            .collect()
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_paired_integer_sum<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, i64>; 4],
) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
    let shape = fields[0].shape();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err(
            "sum inputs must have matching shapes",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let [lower, lower_base, upper, upper_base] = fields.each_ref().map(|field| field.as_array());
    let output = Zip::from(lower)
        .and(lower_base)
        .and(upper)
        .and(upper_base)
        .map_collect(|&a, &b, &c, &d| paired_integer_sum([a, b, c, d]));
    Ok(output.into_pyarray(py))
}
