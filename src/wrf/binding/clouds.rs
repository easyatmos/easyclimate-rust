use super::{temperature_unit, validate_layout};
use crate::wrf::cloud_fraction::{
    CloudField, CloudFractionColumn, CloudFractionOptions, CloudVertical,
};
use crate::wrf::cloud_top_temperature::{CloudOptions, CloudState};
use crate::wrf::parallel;
use crate::wrf::radar_reflectivity::{
    ReflectivityOptions, maximum_reflectivity, reflectivity_from_state, reflectivity_input_valid,
    snow_present,
};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_ctt_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_cloudfrac_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_snow_present, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_dbz_block, module)?)
}

#[pyfunction]
#[pyo3(signature = (fields, input_missing, options, ice=None))]
fn wrf_ctt_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 8],
    input_missing: [Vec<f64>; 9],
    options: (bool, f64, f64, &str, [bool; 3]),
    ice: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape();
    let Some((&levels, outer_shape)) = shape.split_last() else {
        return Err(PyValueError::new_err(
            "CTT requires a trailing vertical dimension",
        ));
    };
    let mut staggered_shape = outer_shape.to_vec();
    staggered_shape.push(levels + 1);
    if levels == 0
        || fields[..5].iter().any(|field| field.shape() != shape)
        || fields[5..7]
            .iter()
            .any(|field| field.shape() != staggered_shape)
        || fields[7].shape() != outer_shape
        || ice.as_ref().is_some_and(|field| field.shape() != shape)
    {
        return Err(PyValueError::new_err(
            "CTT requires matching mass, staggered and surface grids",
        ));
    }
    let layouts: Vec<_> = fields
        .iter()
        .chain(ice.iter())
        .map(|field| field.as_untyped())
        .collect();
    validate_layout(&layouts)?;

    let (
        fill_nocloud,
        optical_threshold,
        missing,
        unit,
        [theta_f32, pressure_f32, geopotential_f32],
    ) = options;
    let options = CloudOptions {
        fill_nocloud,
        optical_threshold,
        missing,
        unit: temperature_unit(unit)?,
        theta_f32,
        pressure_f32,
        geopotential_f32,
    };
    let output_shape = outer_shape.to_vec();
    let [
        theta,
        pressure,
        base_pressure,
        vapor,
        liquid,
        ph,
        phb,
        terrain,
    ] = fields.map(|field| field.as_array().iter().copied().collect::<Vec<_>>());
    let ice = ice.map(|field| field.as_array().iter().copied().collect::<Vec<_>>());
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py.detach(move || {
        let mut output = vec![0.0; terrain.len()];
        parallel::fill(&mut output, pool, |index| {
            let mass = index * levels..(index + 1) * levels;
            let staggered = index * (levels + 1)..(index + 1) * (levels + 1);
            CloudState {
                mass: [&theta, &pressure, &base_pressure, &vapor, &liquid]
                    .map(|field| &field[mass.clone()]),
                ice: ice.as_ref().map(|field| &field[mass]),
                geopotential: [&ph[staggered.clone()], &phb[staggered]],
                terrain: terrain[index],
            }
            .temperature(&input_missing, options)
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&output_shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (mass, height, input_missing, options, terrain=None))]
fn wrf_cloudfrac_block<'py>(
    py: Python<'py>,
    mass: [PyReadonlyArrayDyn<'py, f64>; 4],
    height: Vec<PyReadonlyArrayDyn<'py, f64>>,
    input_missing: Vec<Vec<f64>>,
    options: ([f64; 3], f64, [bool; 3]),
    terrain: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = mass[0].shape();
    let Some((&levels, outer)) = shape.split_last() else {
        return Err(PyValueError::new_err(
            "cloudfrac requires a trailing vertical dimension",
        ));
    };
    let mut staggered = outer.to_vec();
    staggered.push(levels + 1);
    let height_valid = match height.as_slice() {
        [] => terrain.is_none(),
        [height] => height.shape() == shape,
        [ph, phb] => ph.shape() == staggered && phb.shape() == staggered,
        _ => false,
    };
    if levels == 0
        || mass.iter().any(|array| array.shape() != shape)
        || !height_valid
        || terrain.as_ref().is_some_and(|array| array.shape() != outer)
        || input_missing.len() != mass.len() + height.len() + usize::from(terrain.is_some())
    {
        return Err(PyValueError::new_err(
            "cloudfrac requires matching mass, height and surface grids",
        ));
    }
    let layouts: Vec<_> = mass
        .iter()
        .chain(&height)
        .chain(&terrain)
        .map(|field| field.as_untyped())
        .collect();
    validate_layout(&layouts)?;
    let size = outer.iter().product();
    let mut output_shape = outer.to_vec();
    output_shape.push(3);

    let (thresholds, missing, [pressure_f32, humidity_f32, geopotential_f32]) = options;
    let options = CloudFractionOptions {
        thresholds,
        missing,
        pressure_f32,
        humidity_f32,
    };
    let height_count = height.len();
    let has_terrain = terrain.is_some();
    let arrays: Vec<Vec<f64>> = mass
        .into_iter()
        .chain(height)
        .chain(terrain)
        .map(|array| array.as_array().iter().copied().collect())
        .collect();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py.detach(move || {
        let mut output = vec![[0.0; 3]; size];
        parallel::fill(&mut output, pool, |index| {
            let field = |slot: usize, width: usize| CloudField {
                values: &arrays[slot][index * width..(index + 1) * width],
                missing: &input_missing[slot],
            };
            let vertical = match height_count {
                0 => CloudVertical::Pressure,
                1 => CloudVertical::Height(field(4, levels)),
                2 => CloudVertical::Geopotential(
                    [field(4, levels + 1), field(5, levels + 1)],
                    geopotential_f32,
                ),
                _ => unreachable!("validated height fields"),
            };
            CloudFractionColumn {
                mass: std::array::from_fn(|slot| field(slot, levels)),
                vertical,
                terrain: has_terrain.then(|| field(4 + height_count, 1)),
            }
            .fractions(options)
        });
        output.into_flattened()
    });
    let output = ArrayD::from_shape_vec(IxDyn(&output_shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_snow_present(snow: PyReadonlyArrayDyn<'_, f64>, missing: Vec<f64>) -> PyResult<bool> {
    validate_layout(&[snow.as_untyped()])?;
    Ok(snow_present(snow.as_array().iter().copied(), &missing))
}

#[pyfunction]
fn wrf_dbz_block<'py>(
    py: Python<'py>,
    fields: Vec<PyReadonlyArrayDyn<'py, f64>>,
    input_missing: Vec<Vec<f64>>,
    layout: ([bool; 2], bool),
    options: (bool, bool, bool, [bool; 2]),
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let ([has_snow, has_graupel], maximum) = layout;
    if fields.len() != 5 + usize::from(has_snow) + usize::from(has_graupel)
        || input_missing.len() != fields.len()
    {
        return Err(PyValueError::new_err(
            "DBZ requires five state fields plus the specified ice fields",
        ));
    }
    let shape = fields[0].shape();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err(
            "DBZ state arrays must have matching shapes",
        ));
    }
    let (levels, output_shape) = if maximum {
        let Some((&levels, outer)) = shape.split_last() else {
            return Err(PyValueError::new_err(
                "MDBZ requires a trailing vertical dimension",
            ));
        };
        if levels == 0 {
            return Err(PyValueError::new_err(
                "MDBZ requires at least one vertical level",
            ));
        }
        (levels, outer)
    } else {
        (1, shape)
    };
    let layouts: Vec<_> = fields.iter().map(|field| field.as_untyped()).collect();
    validate_layout(&layouts)?;
    let size = output_shape.iter().product();
    let output_shape = output_shape.to_vec();

    let (snow_present, variable_intercepts, liquid_skin, precision) = options;
    let options = ReflectivityOptions {
        snow_present,
        variable_intercepts,
        liquid_skin,
    };
    let fields: Vec<Vec<_>> = fields
        .into_iter()
        .map(|field| field.as_array().iter().copied().collect())
        .collect();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py.detach(move || {
        let reflectivity = |index| {
            let values = fields.iter().map(|field| field[index]);
            if values
                .zip(&input_missing)
                .any(|(value, sentinels)| !reflectivity_input_valid(value, sentinels))
            {
                return f64::NAN;
            }
            let mut point =
                std::array::from_fn(|slot| if slot < 5 { fields[slot][index] } else { 0.0 });
            if has_snow {
                point[5] = fields[5][index];
            }
            if has_graupel {
                point[6] = fields[5 + usize::from(has_snow)][index];
            }
            reflectivity_from_state(point, precision, options)
        };
        let mut result = vec![0.0; size];
        parallel::fill(&mut result, pool, |index| {
            if maximum {
                maximum_reflectivity((index * levels..(index + 1) * levels).map(reflectivity))
            } else {
                reflectivity(index)
            }
        });
        result
    });
    let output = ArrayD::from_shape_vec(IxDyn(&output_shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
