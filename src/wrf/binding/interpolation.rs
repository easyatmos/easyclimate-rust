use super::{fortran_snapshot, validate_layout};
use crate::wrf::cross_sections::{HorizontalSample, VerticalProfile};
use crate::wrf::interplevel::{Interplevel, interpolate_columns, level_is_descending};
use crate::wrf::parallel;
use crate::wrf::smoothing::Smoother;
use crate::wrf::vertical_interpolation::{
    InterpolationError, MonotonicColumn, ThermalInterpolation,
};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn, PyReadwriteArray1, PyReadwriteArray2,
    PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_dinterp3dz, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_dinterp2dxy, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_dinterp1d, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_dfilter2d, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_monotonic, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_vintrp_thermal, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_interp_level_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_interp_level_descending, module)?)
}

#[pyfunction]
fn wrf_dinterp2dxy<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, f64>,
    mut output: PyReadwriteArray2<'py, f64>,
    xy: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = field.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    if !(2..=i32::MAX as usize).contains(&nx) || !(2..=i32::MAX as usize).contains(&ny) {
        return Err(PyValueError::new_err(
            "horizontal interpolation requires both grid dimensions in 2..=2147483647",
        ));
    }
    let points = xy.shape()[1];
    if xy.shape()[0] != 2 || output.shape() != [points, nz] || !output.is_fortran_contiguous() {
        return Err(PyValueError::new_err(
            "xy must have shape (2, npoints) and output must be Fortran-contiguous with shape (npoints, nz)",
        ));
    }
    validate_layout(&[field.as_untyped(), xy.as_untyped(), output.as_untyped()])?;
    let field = fortran_snapshot(&field);
    let xy = xy.as_array();
    let samples: Vec<_> = xy
        .columns()
        .into_iter()
        .map(|point| HorizontalSample::new(nx, ny, point[0], point[1]))
        .collect();
    let output_len = output.len();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let mut result = vec![0.0; output_len];
        parallel::fill(&mut result, pool, |index| {
            let plane = index / points;
            let plane_size = nx * ny;
            samples[index % points].at(&field[plane * plane_size..(plane + 1) * plane_size])
        });
        result
    });
    output.as_slice_mut()?.copy_from_slice(&result);
    Ok((**output).clone())
}

#[pyfunction]
fn wrf_dinterp1d<'py>(
    py: Python<'py>,
    field: PyReadonlyArray1<'py, f64>,
    mut output: PyReadwriteArray1<'py, f64>,
    vertical: PyReadonlyArray1<'py, f64>,
    targets: PyReadonlyArray1<'py, f64>,
    missing: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if field.is_empty() || field.len() != vertical.len() {
        return Err(PyValueError::new_err(
            "field and vertical must have matching nonempty profiles",
        ));
    }
    if output.len() != targets.len() || !output.is_contiguous() {
        return Err(PyValueError::new_err(
            "output must be contiguous and have the same length as targets",
        ));
    }
    validate_layout(&[
        field.as_untyped(),
        vertical.as_untyped(),
        targets.as_untyped(),
        output.as_untyped(),
    ])?;
    let field: Vec<_> = field.as_array().iter().copied().collect();
    let vertical: Vec<_> = vertical.as_array().iter().copied().collect();
    let targets: Vec<_> = targets.as_array().iter().copied().collect();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let profile = VerticalProfile::new(&field, &vertical);
        let mut result = vec![0.0; targets.len()];
        parallel::fill(&mut result, pool, |index| {
            profile.at(targets[index], missing)
        });
        result
    });
    output.as_slice_mut()?.copy_from_slice(&result);
    Ok((**output).clone())
}

#[pyfunction]
fn wrf_dinterp3dz<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, f64>,
    mut output: PyReadwriteArray3<'py, f64>,
    vertical: PyReadonlyArray3<'py, f64>,
    targets: PyReadonlyArray1<'py, f64>,
    missing: f64,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let shape = field.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    if shape.contains(&0) || targets.is_empty() || vertical.shape() != shape {
        return Err(PyValueError::new_err(
            "field and vertical must have matching nonempty shapes and targets must be nonempty",
        ));
    }
    if output.shape() != [nx, ny, targets.len()] || !output.is_fortran_contiguous() {
        return Err(PyValueError::new_err(
            "output must be a Fortran-contiguous array of shape (nx, ny, ntargets)",
        ));
    }
    validate_layout(&[
        field.as_untyped(),
        vertical.as_untyped(),
        targets.as_untyped(),
        output.as_untyped(),
    ])?;

    // Snapshot in Fortran index order before releasing Python.
    let field = fortran_snapshot(&field);
    let vertical = fortran_snapshot(&vertical);
    let targets: Vec<_> = targets.as_array().iter().copied().collect();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        Interplevel::new(&field, &vertical, nx * ny, nz)
            .interpolate_targets(&targets, missing, pool)
    });
    output.as_slice_mut()?.copy_from_slice(&result);
    Ok((**output).clone())
}

#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    reason = "preserve the existing Python binding signature"
)]
fn wrf_monotonic<'py>(
    py: Python<'py>,
    mut output: PyReadwriteArray3<'py, f64>,
    field: PyReadonlyArray3<'py, f64>,
    pressure: PyReadonlyArray3<'py, f64>,
    coriolis: PyReadonlyArray2<'py, f64>,
    direction: i32,
    delta: f64,
    coriolis_switch: i32,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let shape = field.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    if shape.contains(&0) || nz < 2 || pressure.shape() != shape || coriolis.shape() != [nx, ny] {
        return Err(PyValueError::new_err(
            "monotonic requires matching field and pressure arrays with at least two levels and a matching horizontal Coriolis array",
        ));
    }
    if output.shape() != shape || !output.is_fortran_contiguous() || !matches!(direction, -1 | 1) {
        return Err(PyValueError::new_err(
            "monotonic requires an equal-shaped Fortran-contiguous output and direction -1 or 1",
        ));
    }
    validate_layout(&[
        output.as_untyped(),
        field.as_untyped(),
        pressure.as_untyped(),
        coriolis.as_untyped(),
    ])?;
    let field = fortran_snapshot(&field);
    let pressure = fortran_snapshot(&pressure);
    let coriolis: Vec<_> = coriolis
        .as_array()
        .reversed_axes()
        .iter()
        .copied()
        .collect();
    let plane = nx * ny;
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let mut columns = Vec::with_capacity(plane);
        for index in 0..plane {
            columns.push(MonotonicColumn::new(
                nz,
                |k| pressure[k * plane + index],
                direction == 1,
                delta,
            ));
        }
        let mut result = vec![0.0; field.len()];
        parallel::fill(&mut result, pool, |index| {
            let column = index % plane;
            let change_sign = coriolis_switch == 1 && coriolis[column] < 0.0;
            columns[column].at(index / plane, |k| {
                let value = field[k * plane + column];
                if change_sign { -value } else { value }
            })
        });
        result
    });
    output.as_slice_mut()?.copy_from_slice(&result);
    Ok((**output).clone())
}

#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    reason = "preserve the existing Python binding signature"
)]
fn wrf_vintrp_thermal<'py>(
    py: Python<'py>,
    field: PyReadonlyArray3<'py, f64>,
    mut output: PyReadwriteArray3<'py, f64>,
    coordinate: PyReadonlyArray3<'py, f64>,
    targets: PyReadonlyArray1<'py, f64>,
    extrapolate: bool,
    logarithmic: bool,
    missing: f64,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Option<&'static str>)> {
    let shape = field.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    if shape.contains(&0) || coordinate.shape() != shape {
        return Err(PyValueError::new_err(
            "vertical interpolation requires a field and coordinate with matching nonempty shapes",
        ));
    }
    if output.shape() != [nx, ny, targets.len()] || !output.is_fortran_contiguous() {
        return Err(PyValueError::new_err(
            "vertical interpolation output must be Fortran-contiguous with shape (nx, ny, ntargets)",
        ));
    }
    validate_layout(&[
        field.as_untyped(),
        output.as_untyped(),
        coordinate.as_untyped(),
        targets.as_untyped(),
    ])?;
    let field = fortran_snapshot(&field);
    let coordinate = fortran_snapshot(&coordinate);
    let targets: Vec<_> = targets.as_array().iter().copied().collect();
    let plane = nx * ny;
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let interp = ThermalInterpolation::new(missing, extrapolate, logarithmic);
        let mut result = vec![Ok(missing); plane * targets.len()];
        parallel::fill(&mut result, pool, |index| {
            let column = index % plane;
            interp.at(
                nz,
                |k| field[k * plane + column],
                |k| coordinate[k * plane + column],
                targets[index / plane],
            )
        });
        result
    });
    let output_values = output.as_slice_mut()?;
    for (values, slots) in result.chunks(plane).zip(output_values.chunks_mut(plane)) {
        if values.contains(&Err(InterpolationError::LogOfZero)) {
            return Ok((
                (**output).clone(),
                Some(InterpolationError::LogOfZero.message()),
            ));
        }
        if values.contains(&Err(InterpolationError::CollapsedBracket)) {
            return Ok((
                (**output).clone(),
                Some(InterpolationError::CollapsedBracket.message()),
            ));
        }
        for (value, slot) in values.iter().zip(slots) {
            *slot = value.expect("all interpolation columns passed validation");
        }
    }
    Ok(((**output).clone(), None))
}

#[pyfunction]
fn wrf_dfilter2d<'py>(
    py: Python<'py>,
    mut field: PyReadwriteArray2<'py, f64>,
    mut scratch: PyReadwriteArray2<'py, f64>,
    passes: i32,
    missing: f64,
    center_weight: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (nx, ny) = (field.shape()[0], field.shape()[1]);
    if field.shape() != scratch.shape()
        || !field.is_fortran_contiguous()
        || !scratch.is_fortran_contiguous()
    {
        return Err(PyValueError::new_err(
            "smoothing requires Fortran-contiguous field and scratch arrays with matching shapes",
        ));
    }
    validate_layout(&[field.as_untyped(), scratch.as_untyped()])?;
    if passes <= 0 {
        return Ok((**field).clone());
    }
    let mut previous = field.as_slice()?.to_vec();
    let smoother = Smoother::new(nx, ny, missing, center_weight);
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let (result, previous) = py.detach(move || {
        let mut next = vec![0.0; previous.len()];
        for _ in 0..passes {
            parallel::fill(&mut next, pool, |index| smoother.at(&previous, index));
            std::mem::swap(&mut previous, &mut next);
        }
        (previous, next)
    });
    field.as_slice_mut()?.copy_from_slice(&result);
    scratch.as_slice_mut()?.copy_from_slice(&previous);
    Ok((**field).clone())
}

#[pyfunction]
fn wrf_interp_level_descending<'py>(
    py: Python<'py>,
    first: PyReadonlyArrayDyn<'py, f64>,
    last: PyReadonlyArrayDyn<'py, f64>,
    missing: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    if first.shape() != last.shape() {
        return Err(PyValueError::new_err(
            "first and last levels must have matching shapes",
        ));
    }
    validate_layout(&[first.as_untyped(), last.as_untyped()])?;
    let result = first
        .as_array()
        .iter()
        .zip(last.as_array())
        .map(|(&first, &last)| level_is_descending(first, last, &missing))
        .collect();
    let output = ArrayD::from_shape_vec(IxDyn(first.shape()), result)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (field, vertical, targets, descending, missing = None))]
fn wrf_interp_level_block<'py>(
    py: Python<'py>,
    field: PyReadonlyArrayDyn<'py, f64>,
    vertical: PyReadonlyArrayDyn<'py, f64>,
    targets: PyReadonlyArray1<'py, f64>,
    descending: PyReadonlyArrayDyn<'py, bool>,
    missing: Option<[Vec<f64>; 2]>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let Some((&source_levels, outer_shape)) = field.shape().split_last() else {
        return Err(PyValueError::new_err(
            "field must have a trailing vertical dimension",
        ));
    };
    if source_levels == 0
        || targets.is_empty()
        || field.shape() != vertical.shape()
        || descending.shape() != outer_shape
    {
        return Err(PyValueError::new_err(
            "field and vertical must match and the direction must match the nonvertical shape",
        ));
    }
    validate_layout(&[
        field.as_untyped(),
        vertical.as_untyped(),
        targets.as_untyped(),
    ])?;
    let missing = missing.unwrap_or_default();
    let fields = [&field, &vertical].map(|array| array.as_array().iter().copied().collect());
    let targets = targets.as_array().to_vec();
    let descending: Vec<_> = descending.as_array().iter().copied().collect();
    let mut output_shape = outer_shape.to_vec();
    output_shape.push(targets.len());
    let output_len = descending
        .len()
        .checked_mul(targets.len())
        .ok_or_else(|| PyValueError::new_err("interpolation output is too large"))?;
    let pool = if output_len >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        interpolate_columns(fields, missing, source_levels, &targets, &descending, pool)
    });
    let output = ArrayD::from_shape_vec(IxDyn(&output_shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
