use super::{mask_inputs, validate_layout};
use crate::wrf::parallel;
use crate::wrf::precision::round_input;
use crate::wrf::wind::{
    destaggered_wind, lambert_cone, rotate_wind, scale_wind, wind_speed_direction,
};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_destaggered_wind_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_earth_wind_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_wind_speed_direction_block, module)?)
}

#[pyfunction]
fn wrf_destaggered_wind_block<'py>(
    py: Python<'py>,
    left: PyReadonlyArrayDyn<'py, f64>,
    right: PyReadonlyArrayDyn<'py, f64>,
    missing: Vec<f64>,
    input_f32: bool,
    factor: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = left.shape().to_vec();
    if right.shape() != shape {
        return Err(PyValueError::new_err(
            "wind interfaces must have matching shapes",
        ));
    }
    validate_layout(&[left.as_untyped(), right.as_untyped()])?;
    let left: Vec<_> = left.as_array().iter().copied().collect();
    let right: Vec<_> = right.as_array().iter().copied().collect();
    let pool = if left.len() >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let mut output = vec![0.0; left.len()];
        parallel::fill(&mut output, pool, |index| {
            let (left, right) = (left[index], right[index]);
            if missing.contains(&left) || missing.contains(&right) {
                f64::NAN
            } else {
                destaggered_wind(left, right, input_f32, factor)
            }
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_wind_speed_direction_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 2],
    missing: [Vec<f64>; 2],
    precision: [bool; 2],
    factor: f64,
) -> PyResult<[Bound<'py, PyArrayDyn<f64>>; 2]> {
    let shape = fields[0].shape().to_vec();
    if fields[1].shape() != shape {
        return Err(PyValueError::new_err("wind components must share a grid"));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let fields = fields.map(|field| field.as_array().iter().copied().collect());
    let [wind_f32, conversion_f32] = precision;
    let output = py.detach(move || {
        let [u, v] = mask_inputs(fields, missing);
        u.into_iter()
            .zip(v)
            .map(|(u, v)| {
                let [speed, direction] = wind_speed_direction([u, v]);
                (
                    scale_wind(speed, wind_f32, conversion_f32, factor),
                    round_input(direction, wind_f32),
                )
            })
            .unzip::<_, _, Vec<_>, Vec<_>>()
    });
    let into_array = |values| {
        ArrayD::from_shape_vec(IxDyn(&shape), values)
            .map(|array| array.into_pyarray(py))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    };
    Ok([into_array(output.0)?, into_array(output.1)?])
}

type WindRotation = (f64, Option<([f64; 2], [bool; 2])>);

#[pyfunction]
#[pyo3(signature = (wind, missing, precision, factor, coordinates=None, rotation=None))]
fn wrf_earth_wind_block<'py>(
    py: Python<'py>,
    wind: [PyReadonlyArrayDyn<'py, f64>; 2],
    missing: [Vec<f64>; 4],
    precision: [bool; 2],
    factor: f64,
    coordinates: Option<[PyReadonlyArrayDyn<'py, f64>; 2]>,
    rotation: Option<WindRotation>,
) -> PyResult<[Bound<'py, PyArrayDyn<f64>>; 2]> {
    let shape = wind[0].shape().to_vec();
    if wind[1].shape() != shape || coordinates.is_some() != rotation.is_some() {
        return Err(PyValueError::new_err("incompatible WRF earth-wind inputs"));
    }
    validate_layout(&wind.each_ref().map(|field| field.as_untyped()))?;
    let [u_missing, v_missing, lat_missing, lon_missing] = missing;
    let wind = wind.map(|field| field.as_array().iter().copied().collect());
    let coordinates = if let Some(coordinates) = coordinates {
        if coordinates.iter().any(|field| field.shape() != shape) {
            return Err(PyValueError::new_err(
                "wind and coordinates must share a grid",
            ));
        }
        validate_layout(&coordinates.each_ref().map(|field| field.as_untyped()))?;
        let coordinates = coordinates.map(|field| field.as_array().iter().copied().collect());
        Some(coordinates)
    } else {
        None
    };
    let output = py.detach(move || {
        let [u, v] = mask_inputs(wind, [u_missing, v_missing]);
        let rotation =
            rotation.map(|(longitude, latitudes)| (longitude, latitudes.map_or(1.0, lambert_cone)));
        let coordinates = coordinates.map(|coords| mask_inputs(coords, [lat_missing, lon_missing]));
        let [wind_f32, conversion_f32] = precision;
        u.into_iter()
            .zip(v)
            .enumerate()
            .map(|(index, (u, v))| {
                let components = if let (Some([lat, lon]), Some((central_longitude, cone))) =
                    (&coordinates, rotation)
                {
                    rotate_wind([u, v], [lat[index], lon[index]], central_longitude, cone)
                } else {
                    [u, v]
                };
                let [east, north] =
                    components.map(|value| scale_wind(value, wind_f32, conversion_f32, factor));
                (east, north)
            })
            .unzip::<_, _, Vec<_>, Vec<_>>()
    });
    let into_array = |values| {
        ArrayD::from_shape_vec(IxDyn(&shape), values)
            .map(|array| array.into_pyarray(py))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    };
    Ok([into_array(output.0)?, into_array(output.1)?])
}
