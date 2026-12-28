use super::{fortran_snapshot, mask_inputs, temperature_unit, validate_layout};
use crate::wrf::air_temperature::{
    potential_temperature_from_perturbation, temperature_from_state,
};
use crate::wrf::dewpoint::{dewpoint_celsius, dewpoint_from_state};
use crate::wrf::equivalent_potential_temperature::{
    EthPrecision, equivalent_potential_temperature, equivalent_potential_temperature_from_state,
};
use crate::wrf::parallel;
use crate::wrf::precipitable_water::precipitable_water;
use crate::wrf::psadiabatic::AdiabaticTable;
use crate::wrf::relative_humidity::{
    relative_humidity_from_state, relative_humidity_from_temperature,
};
use crate::wrf::temperature::temperature_kelvin;
use crate::wrf::wet_bulb::wet_bulb_from_state;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray1, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray3, PyReadonlyArrayDyn, PyReadwriteArray1, PyReadwriteArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_dcomputetk, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_temperature_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_wet_bulb_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_theta_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_dcomputetd, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_deqthecalc, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_pw_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_rh_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_td_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_eth_block, module)?)
}

#[pyfunction]
fn wrf_deqthecalc<'py>(
    py: Python<'py>,
    vapor: PyReadonlyArray3<'py, f64>,
    temperature: PyReadonlyArray3<'py, f64>,
    pressure: PyReadonlyArray3<'py, f64>,
    mut output: PyReadwriteArray3<'py, f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let shape = vapor.shape();
    if [temperature.shape(), pressure.shape(), output.shape()]
        .iter()
        .any(|other| *other != shape)
        || !output.is_fortran_contiguous()
    {
        return Err(PyValueError::new_err(
            "equivalent potential temperature arrays must have matching shapes and a Fortran-contiguous output",
        ));
    }
    validate_layout(&[
        vapor.as_untyped(),
        temperature.as_untyped(),
        pressure.as_untyped(),
        output.as_untyped(),
    ])?;
    let vapor = fortran_snapshot(&vapor);
    let temperature = fortran_snapshot(&temperature);
    let pressure = fortran_snapshot(&pressure);
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let mut result = vec![0.0; vapor.len()];
        parallel::fill(&mut result, pool, |index| {
            equivalent_potential_temperature(vapor[index], temperature[index], pressure[index])
        });
        result
    });
    output.as_slice_mut()?.copy_from_slice(&result);
    Ok((**output).clone())
}

#[pyfunction]
fn wrf_dcomputetk<'py>(
    py: Python<'py>,
    mut output: PyReadwriteArray1<'py, f64>,
    pressure: PyReadonlyArray1<'py, f64>,
    theta: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let len = pressure.len();
    if len == 0 || theta.len() != len || output.len() != len || !output.is_contiguous() {
        return Err(PyValueError::new_err(
            "temperature arrays must have matching nonempty lengths and a contiguous output",
        ));
    }
    validate_layout(&[
        output.as_untyped(),
        pressure.as_untyped(),
        theta.as_untyped(),
    ])?;
    let pressure = pressure.as_array().to_vec();
    let theta = theta.as_array().to_vec();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let mut result = vec![0.0; len];
        parallel::fill(&mut result, pool, |index| {
            temperature_kelvin(pressure[index], theta[index])
        });
        result
    });
    output.as_slice_mut()?.copy_from_slice(&result);
    Ok((**output).clone())
}

#[pyfunction]
fn wrf_dcomputetd<'py>(
    py: Python<'py>,
    mut output: PyReadwriteArray1<'py, f64>,
    pressure: PyReadonlyArray1<'py, f64>,
    vapor: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let size = pressure.len();
    if vapor.len() != size || output.len() != size || !output.is_contiguous() {
        return Err(PyValueError::new_err(
            "dew point arrays must have matching lengths and a contiguous output",
        ));
    }
    validate_layout(&[
        output.as_untyped(),
        pressure.as_untyped(),
        vapor.as_untyped(),
    ])?;
    let pressure = pressure.as_array().to_vec();
    let vapor = vapor.as_array().to_vec();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let mut result = vec![0.0; size];
        parallel::fill(&mut result, pool, |i| {
            dewpoint_celsius(pressure[i], vapor[i])
        });
        result
    });
    output.as_slice_mut()?.copy_from_slice(&result);
    Ok((**output).clone())
}

#[pyfunction]
fn wrf_eth_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 4],
    missing: [Vec<f64>; 4],
    precision: [bool; 3],
    unit: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape().to_vec();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err(
            "WRF state arrays must have matching shapes",
        ));
    }
    let unit = temperature_unit(unit)?;
    let [theta_f32, pressure_f32, vapor_f32] = precision;
    let precision = EthPrecision {
        theta_f32,
        pressure_f32,
        vapor_f32,
    };
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let fields = fields.map(|field| field.as_array().iter().copied().collect::<Vec<_>>());
    let size = fields[0].len();
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let mut output = vec![0.0; size];
        parallel::fill(&mut output, pool, |index| {
            let state = fields.each_ref().map(|field| field[index]);
            if state.iter().zip(&missing).any(|(value, sentinels)| {
                !sentinels.is_empty() && (value.is_nan() || sentinels.contains(value))
            }) {
                return f64::NAN;
            }
            equivalent_potential_temperature_from_state(state, precision, unit)
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (fields, missing, state=None))]
fn wrf_rh_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 3],
    missing: [Vec<f64>; 4],
    state: Option<(PyReadonlyArrayDyn<'py, f64>, [bool; 2])>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape().to_vec();
    if fields.iter().any(|field| field.shape() != shape)
        || state
            .as_ref()
            .is_some_and(|(base, _)| base.shape() != shape)
    {
        return Err(PyValueError::new_err(
            "relative humidity requires matching grids",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let (base, precision) = if let Some((base, precision)) = state {
        validate_layout(&[base.as_untyped()])?;
        (base.as_array().iter().copied().collect(), Some(precision))
    } else {
        (Vec::new(), None)
    };
    let size = fields[0].len();
    let [vapor, pressure, temperature] =
        fields.map(|field| field.as_array().iter().copied().collect());
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let [vapor, pressure, temperature, base] =
            mask_inputs([vapor, pressure, temperature, base], missing);
        let mut output = vec![0.0; size];
        if let Some(precision) = precision {
            parallel::fill(&mut output, pool, |i| {
                relative_humidity_from_state(
                    [vapor[i], pressure[i], base[i], temperature[i]],
                    precision,
                )
            });
        } else {
            parallel::fill(&mut output, pool, |i| {
                relative_humidity_from_temperature([vapor[i], pressure[i], temperature[i]])
            });
        }
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (fields, missing, precision, unit, vapor=None))]
fn wrf_temperature_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 3],
    missing: [Vec<f64>; 3],
    precision: [bool; 3],
    unit: &str,
    vapor: Option<(PyReadonlyArrayDyn<'py, f64>, Vec<f64>)>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape().to_vec();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err("temperature requires matching grids"));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let unit = temperature_unit(unit)?;
    let size = fields[0].len();
    let values = fields.map(|field| field.as_array().iter().copied().collect());
    let (vapor, vapor_missing) = if let Some((vapor, missing)) = vapor {
        if vapor.shape() != shape {
            return Err(PyValueError::new_err("temperature requires matching grids"));
        }
        validate_layout(&[vapor.as_untyped()])?;
        (vapor.as_array().iter().copied().collect(), missing)
    } else {
        (Vec::new(), Vec::new())
    };
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let fields = mask_inputs(values, missing);
        let [vapor] = mask_inputs([vapor], [vapor_missing]);
        let mut output = vec![0.0; size];
        parallel::fill(&mut output, pool, |i| {
            temperature_from_state(
                fields.each_ref().map(|field| field[i]),
                vapor.get(i).copied(),
                precision,
                unit,
            )
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_wet_bulb_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 4],
    missing: [Vec<f64>; 4],
    precision: [bool; 3],
    unit: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape().to_vec();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err(
            "wet bulb temperature requires matching grids",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let unit = temperature_unit(unit)?;
    let size = fields[0].len();
    let values = fields.map(|field| field.as_array().iter().copied().collect());
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let table = AdiabaticTable::bundled().map_err(PyRuntimeError::new_err)?;
    let output = py
        .detach(move || {
            let fields = mask_inputs(values, missing);
            let mut output = vec![Ok(0.0); size];
            parallel::fill(&mut output, pool, |i| {
                wet_bulb_from_state(
                    table,
                    fields.each_ref().map(|field| field[i]),
                    precision,
                    unit,
                )
            });
            output.into_iter().collect::<Result<Vec<_>, _>>()
        })
        .map_err(|error| {
            PyValueError::new_err(format!(
                "PRS and THTE unreasonable for wet bulb temperature: pressure={} hPa, theta_e={} K",
                error.pressure, error.theta
            ))
        })?;
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_theta_block<'py>(
    py: Python<'py>,
    perturbation: PyReadonlyArrayDyn<'py, f64>,
    missing: Vec<f64>,
    single_precision: bool,
    unit: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    validate_layout(&[perturbation.as_untyped()])?;
    let unit = temperature_unit(unit)?;
    let shape = perturbation.shape().to_vec();
    let size = perturbation.len();
    let values = perturbation.as_array().iter().copied().collect();
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let [values] = mask_inputs([values], [missing]);
        let mut output = vec![0.0; size];
        parallel::fill(&mut output, pool, |i| {
            potential_temperature_from_perturbation(values[i], single_precision, unit)
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_td_block<'py>(
    py: Python<'py>,
    fields: Vec<PyReadonlyArrayDyn<'py, f64>>,
    missing: [Vec<f64>; 3],
    sum_f32: bool,
    unit: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let [pressure, vapor, rest @ ..] = fields.as_slice() else {
        return Err(PyValueError::new_err(
            "dew point requires pressure and vapor",
        ));
    };
    let shape = pressure.shape().to_vec();
    if rest.len() > 1 || fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err("dew point requires matching grids"));
    }
    let layout: Vec<_> = fields.iter().map(|field| field.as_untyped()).collect();
    validate_layout(&layout)?;
    let unit = temperature_unit(unit)?;
    let values = |field: &PyReadonlyArrayDyn<'py, f64>| field.as_array().iter().copied().collect();
    let arrays = [
        values(pressure),
        values(vapor),
        rest.first().map_or_else(Vec::new, values),
    ];
    let size = pressure.len();
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let [pressure, vapor, base] = mask_inputs(arrays, missing);
        let mut output = vec![0.0; size];
        parallel::fill(&mut output, pool, |i| {
            dewpoint_from_state(pressure[i], base.get(i).copied(), vapor[i], sum_f32, unit)
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_pw_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 6],
    missing: [Vec<f64>; 6],
    precision: [bool; 3],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape();
    let Some((&levels, outer_shape)) = shape.split_last() else {
        return Err(PyValueError::new_err("pw requires a vertical dimension"));
    };
    let mut interface_shape = outer_shape.to_vec();
    interface_shape.push(levels + 1);
    if levels == 0
        || fields[..4].iter().any(|field| field.shape() != shape)
        || fields[4..]
            .iter()
            .any(|field| field.shape() != interface_shape)
    {
        return Err(PyValueError::new_err(
            "pw requires matching mass and staggered columns",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let output_shape = outer_shape.to_vec();
    let columns = fields[0].len() / levels;
    let snapshots = fields.map(|field| field.as_array().iter().copied().collect());
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py.detach(move || {
        let [theta, p, pb, vapor, ph, phb] = mask_inputs(snapshots, missing);
        let mut output = vec![0.0; columns];
        parallel::fill(&mut output, pool, |index| {
            let mass = index * levels..(index + 1) * levels;
            let interfaces = index * (levels + 1)..(index + 1) * (levels + 1);
            precipitable_water(
                [&theta, &p, &pb, &vapor].map(|field| &field[mass.clone()]),
                [&ph, &phb].map(|field| &field[interfaces.clone()]),
                precision,
            )
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&output_shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
