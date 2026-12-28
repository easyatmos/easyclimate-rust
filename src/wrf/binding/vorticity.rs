use super::{mask_inputs, validate_layout};
use crate::wrf::absolute_vorticity::VorticityPlane;
use crate::wrf::omega::omega_from_state;
use crate::wrf::parallel;
use crate::wrf::potential_vorticity::{PotentialVorticityVolume, prepare_state};
use crate::wrf::storm_relative_helicity::helicity_from_state;
use crate::wrf::updraft_helicity::{UpdraftGrid, UpdraftOptions};
use numpy::ndarray::{Array2, Array3, ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_avo_plane, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_pvo_volume, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_helicity_block, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_updraft_helicity_volume, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_omega_block, module)?)
}

#[pyfunction]
fn wrf_avo_plane<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArray2<'py, f64>; 6],
    missing: [Vec<f64>; 6],
    dx: f64,
    dy: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let [ny, nx] = [fields[4].shape()[0], fields[4].shape()[1]];
    let shapes = [
        [ny, nx + 1],
        [ny + 1, nx],
        [ny, nx + 1],
        [ny + 1, nx],
        [ny, nx],
        [ny, nx],
    ];
    if nx == 0
        || ny == 0
        || fields
            .iter()
            .zip(shapes)
            .any(|(field, shape)| field.shape() != shape)
    {
        return Err(PyValueError::new_err(
            "incompatible WRF vorticity grid shapes",
        ));
    }
    if !dx.is_finite() || !dy.is_finite() || dx <= 0.0 || dy <= 0.0 {
        return Err(PyValueError::new_err(
            "WRF DX and DY must be positive and finite",
        ));
    }

    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let snapshots = fields.map(|field| field.as_array().iter().copied().collect::<Vec<_>>());
    let pool = if ny * nx >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let [u, v, map_u, map_v, map_mass, coriolis] = mask_inputs(snapshots, missing);
        let plane = VorticityPlane {
            u: &u,
            v: &v,
            map_u: &map_u,
            map_v: &map_v,
            map_mass: &map_mass,
            coriolis: &coriolis,
            nx,
            ny,
            dx,
            dy,
        };
        let mut output = vec![0.0; ny * nx];
        parallel::fill(&mut output, pool, |index| plane.at(index));
        output
    });
    let output = Array2::from_shape_vec((ny, nx), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_pvo_volume<'py>(
    py: Python<'py>,
    volumes: [PyReadonlyArray3<'py, f64>; 5],
    grids: [PyReadonlyArray2<'py, f64>; 4],
    missing: [Vec<f64>; 9],
    spacing: [f64; 2],
    precision: [bool; 2],
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let shape = volumes[2].shape();
    let [nz, ny, nx] = [shape[0], shape[1], shape[2]];
    let volume_shapes = [
        [nz, ny, nx + 1],
        [nz, ny + 1, nx],
        [nz, ny, nx],
        [nz, ny, nx],
        [nz, ny, nx],
    ];
    let grid_shapes = [[ny, nx + 1], [ny + 1, nx], [ny, nx], [ny, nx]];
    if shape.contains(&0)
        || volumes
            .iter()
            .zip(volume_shapes)
            .any(|(array, shape)| array.shape() != shape)
        || grids
            .iter()
            .zip(grid_shapes)
            .any(|(array, shape)| array.shape() != shape)
    {
        return Err(PyValueError::new_err(
            "incompatible WRF vorticity grid shapes",
        ));
    }
    if spacing.iter().any(|&step| !step.is_finite() || step <= 0.0) {
        return Err(PyValueError::new_err(
            "WRF DX and DY must be positive and finite",
        ));
    }
    validate_layout(&volumes.each_ref().map(|field| field.as_untyped()))?;
    validate_layout(&grids.each_ref().map(|field| field.as_untyped()))?;
    let [u, v, theta, p, pb] = volumes.map(|field| field.as_array().iter().copied().collect());
    let [map_u, map_v, map_mass, coriolis] =
        grids.map(|field| field.as_array().iter().copied().collect());
    let size = nz * ny * nx;
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py.detach(move || {
        let [
            u,
            v,
            mut theta,
            mut pressure,
            pb,
            map_u,
            map_v,
            map_mass,
            coriolis,
        ] = mask_inputs(
            [u, v, theta, p, pb, map_u, map_v, map_mass, coriolis],
            missing,
        );
        prepare_state(&mut theta, &mut pressure, &pb, precision);
        let volume = PotentialVorticityVolume {
            u: &u,
            v: &v,
            theta: &theta,
            pressure: &pressure,
            map_u: &map_u,
            map_v: &map_v,
            map_mass: &map_mass,
            coriolis: &coriolis,
            shape: [nz, ny, nx],
            spacing,
        };
        let mut output = vec![0.0; size];
        parallel::fill(&mut output, pool, |index| volume.at(index));
        output
    });
    let output = Array3::from_shape_vec((nz, ny, nx), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_updraft_helicity_volume<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 6],
    missing: [Vec<f64>; 6],
    spacing: [f64; 2],
    bounds: [f64; 2],
    single_precision: [bool; 3],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let [nz, ny, staggered_x] = fields[3].shape() else {
        return Err(PyValueError::new_err("U must be a staggered WRF volume"));
    };
    let (nz, ny, nx) = (*nz, *ny, staggered_x.saturating_sub(1));
    let shapes: [&[usize]; 6] = [
        &[nz + 1, ny, nx],
        &[nz + 1, ny, nx],
        &[ny, nx],
        &[nz, ny, nx + 1],
        &[nz, ny + 1, nx],
        &[nz + 1, ny, nx],
    ];
    if nz < 4
        || nx == 0
        || ny == 0
        || fields
            .iter()
            .zip(shapes)
            .any(|(field, shape)| field.shape() != shape)
    {
        return Err(PyValueError::new_err(
            "incompatible WRF updraft helicity grid shapes",
        ));
    }
    if spacing.iter().any(|dx| !dx.is_finite() || *dx <= 0.0) {
        return Err(PyValueError::new_err(
            "WRF DX and DY must be positive and finite",
        ));
    }
    if !bounds.iter().all(|bound| bound.is_finite()) || bounds[0] >= bounds[1] {
        return Err(PyValueError::new_err(
            "updraft helicity requires finite bounds with bottom below top",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let fields = fields.map(|field| field.as_array().iter().copied().collect());
    let pool = if ny * nx >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let fields = mask_inputs(fields, missing);
        let grid = UpdraftGrid::new([nz, ny, nx], fields.each_ref().map(Vec::as_slice));
        let options = UpdraftOptions {
            spacing,
            bounds,
            single_precision,
        };
        let mut output = vec![0.0; ny * nx];
        parallel::fill(&mut output, pool, |index| grid.at(index, options));
        output
    });
    let output = Array2::from_shape_vec((ny, nx), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}

#[pyfunction]
fn wrf_omega_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 6],
    missing: [Vec<f64>; 6],
    single_precision: [bool; 3],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape().to_vec();
    if fields.iter().any(|field| field.shape() != shape) {
        return Err(PyValueError::new_err(
            "omega requires matching mass-grid arrays",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let fields = fields.map(|field| field.as_array().iter().copied().collect::<Vec<_>>());
    let size = fields[0].len();
    let pool = if size >= 4096 {
        parallel::pool().map_err(PyRuntimeError::new_err)?
    } else {
        None
    };
    let output = py.detach(move || {
        let fields = mask_inputs(fields, missing);
        let mut output = vec![0.0; size];
        parallel::fill(&mut output, pool, |index| {
            omega_from_state(
                fields.each_ref().map(|field| field[index]),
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
fn wrf_helicity_block<'py>(
    py: Python<'py>,
    fields: [PyReadonlyArrayDyn<'py, f64>; 7],
    input_missing: [Vec<f64>; 7],
    top: f64,
    winds_f32: [bool; 2],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = fields[0].shape();
    let Some((&levels, outer_shape)) = shape.split_last() else {
        return Err(PyValueError::new_err(
            "helicity requires a vertical dimension",
        ));
    };
    if fields[..5].iter().any(|field| field.shape() != shape)
        || fields[5..].iter().any(|field| field.shape() != outer_shape)
    {
        return Err(PyValueError::new_err(
            "helicity requires matching mass and surface grids",
        ));
    }
    validate_layout(&fields.each_ref().map(|field| field.as_untyped()))?;
    let output_shape = outer_shape.to_vec();
    let snapshots = fields.map(|field| field.as_array().iter().copied().collect::<Vec<_>>());
    let pool = parallel::pool().map_err(PyRuntimeError::new_err)?;
    let output = py.detach(move || {
        let [u_left, u_right, v_left, v_right, geopt, terrain, latitude] =
            snapshots.each_ref().map(Vec::as_slice);
        let mut output = vec![0.0; terrain.len()];
        parallel::fill(&mut output, pool, |index| {
            let mass = index * levels..(index + 1) * levels;
            helicity_from_state(
                [u_left, u_right, v_left, v_right, geopt].map(|values| &values[mass.clone()]),
                [terrain[index], latitude[index]],
                &input_missing,
                top,
                winds_f32,
            )
        });
        output
    });
    let output = ArrayD::from_shape_vec(IxDyn(&output_shape), output)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(output.into_pyarray(py))
}
