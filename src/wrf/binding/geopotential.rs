use super::validate_layout;
use crate::wrf::geopotential::{geopotential, height_from_fields};
use crate::wrf::parallel;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_geopotential_block, module)?)
}

#[pyfunction]
#[pyo3(signature = (fields, input_missing, single_precision, height = None, paired_sum = false))]
fn wrf_geopotential_block<'py>(
    py: Python<'py>,
    fields: Vec<PyReadonlyArrayDyn<'py, f64>>,
    input_missing: Vec<Vec<f64>>,
    single_precision: bool,
    height: Option<(f64, bool)>,
    paired_sum: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let subtract_terrain = height.is_some_and(|(_, subtract_terrain)| subtract_terrain);
    let state_count = fields.len().saturating_sub(usize::from(subtract_terrain));
    if !matches!(state_count, 1 | 2 | 4)
        || fields.len() != input_missing.len()
        || (paired_sum && state_count != 1)
    {
        return Err(PyValueError::new_err(
            "geopotential needs height, one interface, or two interfaces",
        ));
    }
    let shape = fields[0].shape().to_vec();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err(
            "geopotential inputs must have matching shapes",
        ));
    }
    let layouts: Vec<_> = fields.iter().map(|field| field.as_untyped()).collect();
    validate_layout(&layouts)?;
    let fields: Vec<Vec<_>> = fields
        .into_iter()
        .map(|field| field.as_array().iter().copied().collect())
        .collect();
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py.detach(move || {
        let mut output = vec![0.0; fields[0].len()];
        parallel::fill(&mut output, pool, |index| {
            let mut values = [0.0; 5];
            for (value, field) in values.iter_mut().zip(&fields) {
                *value = field[index];
            }
            let state = &values[..state_count];
            match height {
                Some((factor, _)) => {
                    let terrain = subtract_terrain
                        .then(|| (values[state_count], input_missing[state_count].as_slice()));
                    height_from_fields(
                        state,
                        &input_missing,
                        single_precision,
                        paired_sum,
                        terrain,
                        factor,
                    )
                }
                None => geopotential(state, &input_missing, single_precision),
            }
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
