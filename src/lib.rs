use pyo3::prelude::*;

#[pyfunction]
fn add(left: u64, right: u64) -> u64 {
    left + right
}

#[pymodule]
#[pyo3(name = "_easyclimate_rust")]
fn easyclimate_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(add, m)?)?;

    //wet_bulb module
    m.add_function(wrap_pyfunction!(wet_bulb::calc_wet_bulb_temperature, m)?)?;
    m.add_function(wrap_pyfunction!(
        wet_bulb::calc_wet_bulb_temperature_checked,
        m
    )?)?;

    // sphere_laplacian module (NumPy interface)
    m.add_function(wrap_pyfunction!(
        sphere_laplacian::calc_sphere_laplacian_numpy,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        sphere_laplacian::calc_sphere_laplacian_conservative_numpy,
        m
    )?)?;

    // detrend_spatial module - high-performance spatial detrending
    m.add_function(wrap_pyfunction!(
        detrend_spatial::calc_detrend_spatial_3d,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        detrend_spatial::calc_detrend_spatial_3d_chunked,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        detrend_spatial::calc_detrend_spatial_flexible,
        m
    )?)?;

    // interp1d
    m.add_function(wrap_pyfunction!(interp1d::interp1d_linear_core, m)?)?;
    m.add_function(wrap_pyfunction!(interp1d::interp1d_linear_2d_py, m)?)?;
    m.add_function(wrap_pyfunction!(interp1d::interp1d_linear_3d_py, m)?)?;
    m.add_function(wrap_pyfunction!(interp1d::interp1d_linear_4d_py, m)?)?;

    // fastbarnes
    m.add_function(wrap_pyfunction!(barnes::barnes, m)?)?;
    m.add_function(wrap_pyfunction!(barnes::radius_mask_2d, m)?)?;

    // fastbarnes S2
    m.add_function(wrap_pyfunction!(barnes_s2::barnes_s2, m)?)?;

    // gill model
    m.add_function(wrap_pyfunction!(gill::gill_simulate, m)?)?;

    //vibeta
    m.add_function(wrap_pyfunction!(vibeta::dvibeta, m)?)?;
    m.add_function(wrap_pyfunction!(vibeta::dvibeta_batch, m)?)?;
    m.add_function(wrap_pyfunction!(vibeta::dvibeta_batch_sum_norm, m)?)?;
    m.add_function(wrap_pyfunction!(vibeta::dvibeta_batch_noreyon, m)?)?;
    m.add_function(wrap_pyfunction!(vibeta::dvibeta_batch_sum_norm_noreyon, m)?)?;

    //rvdv
    m.add_function(wrap_pyfunction!(rvdv::dvrfidf, m)?)?;
    m.add_function(wrap_pyfunction!(rvdv::ddvfidf, m)?)?;
    m.add_function(wrap_pyfunction!(rvdv::ddvfidf_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rvdv::dvrfidf_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rvdv::ddvfidf_batch_noreyon, m)?)?;
    m.add_function(wrap_pyfunction!(rvdv::dvrfidf_batch_noreyon, m)?)?;

    wrf::register(m)?;

    Ok(())
}

// Declare module
mod barnes;
mod barnes_s2;
mod detrend_spatial;
mod gill;
mod interp1d;
mod lambert;
mod rvdv;
mod sphere_laplacian;
mod vibeta;
mod wet_bulb;
mod wrf;
