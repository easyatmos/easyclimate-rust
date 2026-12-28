use super::validate_layout;
use crate::wrf::missing::{IntegerDtype, integer_with_missing, mask_field};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_integer_field_with_missing, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_prepare_integer_field, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_float_field_with_missing, module)?)
}

#[pyfunction]
fn wrf_integer_field_with_missing<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, u64>,
    signed: bool,
    integer_missing: Vec<u64>,
    float_missing: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    integer_array(py, field, signed, integer_missing, float_missing)
}

#[pyfunction]
fn wrf_prepare_integer_field<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, u64>,
    dtype: (u8, bool),
    sentinels: Vec<(i128, u8, bool)>,
    floating: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (bits, signed) = dtype;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return Err(PyValueError::new_err("unsupported integer field width"));
    }
    let (integer, floating) = IntegerDtype { bits, signed }.classify(sentinels, floating);
    integer_array(py, field, signed, integer, floating)
}

fn integer_array<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, u64>,
    signed: bool,
    integer_missing: Vec<u64>,
    float_missing: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    validate_layout(&[field.as_untyped()])?;
    let shape = field.shape().to_vec();
    let values: Vec<_> = field.as_array().iter().copied().collect();
    let output = py.detach(move || {
        values
            .into_iter()
            .map(|value| integer_with_missing(value, signed, &integer_missing, &float_missing))
            .collect()
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_float_field_with_missing<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, f64>,
    missing: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    validate_layout(&[field.as_untyped()])?;
    let shape = field.shape().to_vec();
    let mut values: Vec<_> = field.as_array().iter().copied().collect();
    let values = py.detach(move || {
        mask_field(&mut values, &missing);
        values
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
