use super::validate_layout;
use crate::wrf::cape::{
    CapeColumn, CapeFields, CapeStateBlock, PressureEndpoint, PressureEndpoints, StatePrecision,
    collect_products,
};
use crate::wrf::parallel;
use crate::wrf::psadiabatic::{AdiabaticTable, MissingTemperature};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray1, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray3, PyReadonlyArrayDyn, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::ThreadPool;
use std::path::{Path, PathBuf};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_dcapecalc3d, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_psadiabatic_table, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_cape_2d_columns, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_cape_state_block, module)?)
}

fn read_psadiabatic_table(path: &Path) -> Result<AdiabaticTable, String> {
    let read_error = |error: &dyn std::fmt::Display| {
        format!(
            "Could not read CAPE lookup table {}: {error}",
            path.display()
        )
    };
    let bytes = std::fs::read(path).map_err(|error| read_error(&error))?;
    if bytes.starts_with(b"CDF") || bytes.starts_with(b"\x89HDF\r\n\x1a\n") {
        return AdiabaticTable::from_netcdf(&bytes).map_err(|error| read_error(&error));
    }
    let text = std::str::from_utf8(&bytes).map_err(|error| read_error(&error))?;
    AdiabaticTable::parse(text).map_err(str::to_owned)
}

#[pyfunction]
#[pyo3(signature = (path=None))]
fn wrf_psadiabatic_table(
    py: Python<'_>,
    path: Option<PathBuf>,
) -> PyResult<[Bound<'_, PyArray1<f64>>; 3]> {
    let table = py
        .detach(move || match path {
            Some(path) => read_psadiabatic_table(&path),
            None => AdiabaticTable::bundled().cloned().map_err(str::to_owned),
        })
        .map_err(PyValueError::new_err)?;
    Ok(table
        .into_arrays()
        .map(|values| PyArray1::from_vec(py, values)))
}

type CapeResult<'py> = (
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Option<String>,
);

#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    reason = "preserve the existing Python binding signature"
)]
fn wrf_dcapecalc3d<'py>(
    py: Python<'py>,
    pressure: PyReadonlyArray3<'py, f64>,
    temperature: PyReadonlyArray3<'py, f64>,
    vapor: PyReadonlyArray3<'py, f64>,
    height: PyReadonlyArray3<'py, f64>,
    mut cape: PyReadwriteArray3<'py, f64>,
    mut cin: PyReadwriteArray3<'py, f64>,
    missing: f64,
    table_path: PathBuf,
) -> PyResult<CapeResult<'py>> {
    let shape = pressure.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    if shape.contains(&0)
        || [
            temperature.shape(),
            vapor.shape(),
            height.shape(),
            cape.shape(),
            cin.shape(),
        ]
        .iter()
        .any(|other| *other != shape)
        || !cape.is_fortran_contiguous()
        || !cin.is_fortran_contiguous()
    {
        return Err(PyValueError::new_err(
            "CAPE requires inputs and outputs with matching nonempty shapes and Fortran-contiguous outputs",
        ));
    }
    validate_layout(&[
        pressure.as_untyped(),
        temperature.as_untyped(),
        vapor.as_untyped(),
        height.as_untyped(),
        cape.as_untyped(),
        cin.as_untyped(),
    ])?;
    let [pressure, temperature, vapor, height] =
        [pressure, temperature, vapor, height].map(|array| {
            array
                .as_array()
                .permuted_axes([1, 0, 2])
                .iter()
                .copied()
                .collect::<Vec<_>>()
        });
    let plane = nx * ny;
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let result = py.detach(move || {
        let table = read_psadiabatic_table(&table_path)?;
        let mut result = vec![Ok(Vec::new()); plane];
        parallel::fill(&mut result, pool, |index| {
            let column = index * nz..(index + 1) * nz;
            CapeColumn::new(
                &pressure[column.clone()],
                &temperature[column.clone()],
                &vapor[column.clone()],
                &height[column],
            )
            .calculate(&table, missing)
        });
        result.into_iter().collect::<Result<Vec<_>, _>>().map_err(|error| {
            format!(
                "capecalc3d: Tried to access missing temperature in lookup table. Prs and Thte probably unreasonable. prs,thte= {} {}",
                error.pressure, error.theta
            )
        })
    });
    match result {
        Ok(columns) => {
            let cape_values = cape.as_slice_mut()?;
            let cin_values = cin.as_slice_mut()?;
            for (column, values) in columns.into_iter().enumerate() {
                for (level, [cape, cin]) in values.into_iter().enumerate() {
                    let index = level * plane + column;
                    cape_values[index] = cape;
                    cin_values[index] = cin;
                }
            }
            Ok(((**cape).clone(), (**cin).clone(), None))
        }
        Err(error) => Ok(((**cape).clone(), (**cin).clone(), Some(error))),
    }
}

#[pyfunction]
fn wrf_cape_2d_columns<'py>(
    py: Python<'py>,
    profiles: [PyReadonlyArrayDyn<'py, f64>; 4],
    terrain: PyReadonlyArrayDyn<'py, f64>,
    surface_pressure: PyReadonlyArrayDyn<'py, f64>,
    missing: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = profiles[0].shape();
    let Some((&levels, outer_shape)) = shape.split_last() else {
        return Err(PyValueError::new_err(
            "CAPE requires a trailing vertical dimension",
        ));
    };
    if levels < 3
        || profiles.iter().any(|profile| profile.shape() != shape)
        || terrain.shape() != outer_shape
        || surface_pressure.shape() != outer_shape
    {
        return Err(PyValueError::new_err(
            "CAPE requires matching profiles with at least three levels and matching surface fields",
        ));
    }
    let columns = terrain.len();
    let mut output_shape = outer_shape.to_vec();
    output_shape.push(4);
    let [pressure, temperature, vapor, height] = profiles.each_ref().map(|p| p.as_untyped());
    validate_layout(&[
        pressure,
        temperature,
        vapor,
        height,
        terrain.as_untyped(),
        surface_pressure.as_untyped(),
    ])?;
    let [pressure, temperature, vapor, height] =
        profiles.map(|field| field.as_array().iter().copied().collect::<Vec<_>>());
    let terrain: Vec<_> = terrain.as_array().iter().copied().collect();
    let surface_pressure: Vec<_> = surface_pressure.as_array().iter().copied().collect();
    cape_product_array(py, &output_shape, move |table, pool| {
        collect_products(columns, pool, |index| {
            let column = index * levels..(index + 1) * levels;
            CapeColumn::new(
                &pressure[column.clone()],
                &temperature[column.clone()],
                &vapor[column.clone()],
                &height[column],
            )
            .calculate_2d(terrain[index], surface_pressure[index], table, missing)
        })
    })
}

fn cape_product_array<'py>(
    py: Python<'py>,
    output_shape: &[usize],
    calculate: impl FnOnce(&AdiabaticTable, Option<&ThreadPool>) -> Result<Vec<f64>, MissingTemperature>
    + Send,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py
        .detach(move || {
            let table = AdiabaticTable::bundled().map_err(str::to_owned)?;
            calculate(table, pool).map_err(|error| {
                format!(
                    "CAPE lookup table has no temperature for pressure {} and theta_e {}",
                    error.pressure, error.theta
                )
            })
        })
        .map_err(PyValueError::new_err)?;
    let output = ArrayD::from_shape_vec(IxDyn(output_shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

fn cape_fields<T>(
    [
        theta,
        pressure,
        base_pressure,
        vapor,
        geopotential,
        base_geopotential,
        terrain,
        surface_pressure_pa,
    ]: [T; 8],
) -> CapeFields<T> {
    CapeFields {
        theta,
        pressure,
        base_pressure,
        vapor,
        geopotential,
        base_geopotential,
        terrain,
        surface_pressure_pa,
    }
}

#[pyfunction]
fn wrf_cape_state_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 8],
    first_pressure: [PyReadonlyArray1<'py, f64>; 2],
    input_missing: [Vec<f64>; 8],
    precision: [bool; 2],
    missing: f64,
    three_dimensional: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let inputs = cape_fields(fields.each_ref());
    let shape = inputs.theta.shape();
    let Some((&levels, outer_shape)) = shape.split_last() else {
        return Err(PyValueError::new_err(
            "CAPE requires a trailing vertical dimension",
        ));
    };
    let mut staggered_shape = outer_shape.to_vec();
    staggered_shape.push(levels + 1);
    if levels < if three_dimensional { 1 } else { 3 }
        || [inputs.pressure, inputs.base_pressure, inputs.vapor]
            .iter()
            .any(|field| field.shape() != shape)
        || [inputs.geopotential, inputs.base_geopotential]
            .iter()
            .any(|field| field.shape() != staggered_shape)
        || [inputs.terrain, inputs.surface_pressure_pa]
            .iter()
            .any(|field| field.shape() != outer_shape)
        || first_pressure.iter().any(|field| field.len() != levels)
    {
        return Err(PyValueError::new_err(
            "CAPE requires matching mass, staggered and surface grids with enough vertical levels",
        ));
    }
    let mut output_shape = outer_shape.to_vec();
    if three_dimensional {
        output_shape.extend([levels, 2]);
    } else {
        output_shape.push(4);
    }
    let layouts: Vec<_> = fields
        .iter()
        .map(|field| field.as_untyped())
        .chain(first_pressure.iter().map(|field| field.as_untyped()))
        .collect();
    validate_layout(&layouts)?;
    let [pressure_f32, geopotential_f32] = precision;
    let precision = StatePrecision {
        pressure_f32,
        geopotential_f32,
    };
    let [p, pb] = first_pressure.each_ref().map(|field| field.as_array());
    let endpoint = |index| PressureEndpoint {
        pressure: p[index],
        base_pressure: pb[index],
    };
    let endpoints = PressureEndpoints {
        first: endpoint(0),
        last: endpoint(levels - 1),
    };
    let fields = cape_fields(fields.map(|field| field.as_array().iter().copied().collect()));
    let missing_fields = cape_fields(input_missing);
    cape_product_array(py, &output_shape, move |table, pool| {
        let fields = fields.with_missing(missing_fields);
        CapeStateBlock::new(fields, endpoints, levels, precision).calculate(
            table,
            missing,
            three_dimensional,
            pool,
        )
    })
}
