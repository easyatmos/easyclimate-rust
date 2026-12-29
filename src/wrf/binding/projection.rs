use crate::wrf::lambert::Lambert;
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrf_lambert_to_grid, module)?)?;
    module.add_function(wrap_pyfunction!(wrf_lambert_to_latlon, module)?)
}

fn lambert(parameters: [f64; 8]) -> Lambert {
    let [
        true_lat_1,
        true_lat_2,
        standard_lon,
        reference_lat,
        reference_lon,
        known_i,
        known_j,
        dx,
    ] = parameters;
    Lambert::new(
        [true_lat_1, true_lat_2],
        standard_lon,
        [reference_lat, reference_lon],
        [known_i, known_j],
        dx,
    )
}

#[pyfunction]
fn wrf_lambert_to_grid(parameters: [f64; 8], latitude: f64, longitude: f64) -> (f64, f64) {
    let [j, i] = lambert(parameters).to_grid(latitude, longitude);
    (j, i)
}

#[pyfunction]
fn wrf_lambert_to_latlon(parameters: [f64; 8], i: f64, j: f64) -> (f64, f64) {
    let [latitude, longitude] = lambert(parameters).to_latlon(i, j);
    (latitude, longitude)
}
