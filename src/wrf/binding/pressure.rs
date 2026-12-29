use super::{fortran_snapshot, mask_inputs, validate_layout};
use crate::wrf::parallel;
use crate::wrf::pressure::full_pressure;
use crate::wrf::sea_level_pressure::{
    SeaLevelPressure, first_error, prepare_slp_state, slp_error_message,
};
use numpy::ndarray::{Array2, ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_dcomputeseaprs, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_slp_volume, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_full_pressure_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_integer_pressure_sum, module)?)
}

#[pyfunction]
fn wrf_dcomputeseaprs<'py>(
    py: Python<'py>,
    height: PyReadonlyArray3<'py, f64>,
    temperature: PyReadonlyArray3<'py, f64>,
    pressure: PyReadonlyArray3<'py, f64>,
    vapor: PyReadonlyArray3<'py, f64>,
    mut output: PyReadwriteArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<String>)> {
    let shape = height.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    if shape.contains(&0)
        || [temperature.shape(), pressure.shape(), vapor.shape()]
            .iter()
            .any(|other| *other != shape)
    {
        return Err(PyValueError::new_err(
            "SLP inputs must have matching nonempty shapes",
        ));
    }
    if output.shape() != [nx, ny] || !output.is_fortran_contiguous() {
        return Err(PyValueError::new_err(
            "SLP output must be a Fortran-contiguous array of shape (nx, ny)",
        ));
    }
    validate_layout(&[
        height.as_untyped(),
        temperature.as_untyped(),
        pressure.as_untyped(),
        vapor.as_untyped(),
        output.as_untyped(),
    ])?;
    let height = fortran_snapshot(&height);
    let temperature = fortran_snapshot(&temperature);
    let pressure = fortran_snapshot(&pressure);
    let vapor = fortran_snapshot(&vapor);
    let plane = output.len();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let columns = SeaLevelPressure::new(&height, &temperature, &pressure, &vapor, plane, nz);
        let mut result = vec![Ok(0.0); plane];
        parallel::fill(&mut result, pool, |index| columns.at(index));
        result
    });
    if let Some((index, error)) = first_error(&result) {
        return Ok((
            (**output).clone(),
            Some(slp_error_message(index, nx, error)),
        ));
    }
    for (slot, value) in output.as_slice_mut()?.iter_mut().zip(result) {
        *slot = value.expect("all SLP columns passed validation");
    }
    Ok(((**output).clone(), None))
}

#[pyfunction]
#[pyo3(signature = (pressure, base_pressure, missing, options))]
fn wrf_full_pressure_block<'py>(
    py: Python<'py>,
    pressure: PyReadonlyArrayDyn<'py, f64>,
    base_pressure: Option<PyReadonlyArrayDyn<'py, f64>>,
    missing: [Vec<f64>; 2],
    options: (Option<f64>, [bool; 2]),
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = pressure.shape().to_vec();
    if let Some(base) = &base_pressure {
        if base.shape() != shape {
            return Err(PyValueError::new_err(
                "pressure arrays must have matching shapes",
            ));
        }
        validate_layout(&[base.as_untyped()])?;
    }
    validate_layout(&[pressure.as_untyped()])?;
    let pressure: Vec<_> = pressure.as_array().iter().copied().collect();
    let base =
        base_pressure.map_or_else(Vec::new, |base| base.as_array().iter().copied().collect());
    let size = pressure.len();
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let (factor, single_precision) = options;
    let output = py.detach(move || {
        let [pressure, base] = mask_inputs([pressure, base], missing);
        let mut output = vec![0.0; size];
        parallel::fill(&mut output, pool, |index| {
            full_pressure(
                pressure[index],
                base.get(index).copied(),
                factor,
                single_precision,
            )
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_integer_pressure_sum<'py>(
    py: Python<'py>,
    pressure: PyReadonlyArrayDyn<'py, i64>,
    base_pressure: PyReadonlyArrayDyn<'py, i64>,
) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
    let shape = pressure.shape().to_vec();
    if base_pressure.shape() != shape {
        return Err(PyValueError::new_err(
            "pressure arrays must have matching shapes",
        ));
    }
    validate_layout(&[pressure.as_untyped(), base_pressure.as_untyped()])?;
    let output = pressure
        .as_array()
        .iter()
        .zip(base_pressure.as_array().iter())
        .map(|(&pressure, &base)| pressure.wrapping_add(base))
        .collect();
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (fields, missing, precision, factor=None))]
fn wrf_slp_volume<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArray3<'py, f64>; 6],
    missing: [Vec<f64>; 6],
    precision: [bool; 3],
    factor: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = fields[0].shape();
    let (nz, ny, nx) = (shape[0], shape[1], shape[2]);
    if shape.contains(&0)
        || fields[..4].iter().any(|field| field.shape() != shape)
        || fields[4..]
            .iter()
            .any(|field| field.shape() != [nz + 1, ny, nx])
    {
        return Err(PyValueError::new_err(
            "SLP requires matching nonempty mass and staggered grids",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let snapshots = fields.map(|field| field.as_array().iter().copied().collect());
    let plane = ny * nx;
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let snapshots = mask_inputs(snapshots, missing);
        let [height, temperature, pressure, vapor] =
            prepare_slp_state(snapshots.each_ref().map(Vec::as_slice), plane, precision);
        let columns = SeaLevelPressure::new(&height, &temperature, &pressure, &vapor, plane, nz);
        let mut result = vec![Ok(0.0); plane];
        parallel::fill(&mut result, pool, |index| {
            columns
                .at_with_missing(index)
                .map(|value| factor.map_or(value, |scale| value * scale))
        });
        result
    });
    if let Some((index, error)) = first_error(&result) {
        return Err(PyValueError::new_err(slp_error_message(index, nx, error)));
    }
    let output = result
        .into_iter()
        .map(|value| value.expect("all SLP columns passed validation"))
        .collect();
    let output = Array2::from_shape_vec((ny, nx), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
