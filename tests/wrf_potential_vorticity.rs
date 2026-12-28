#![allow(dead_code)]

mod common;

#[path = "../src/wrf/absolute_vorticity.rs"]
mod absolute_vorticity;
#[path = "../src/wrf/geopotential.rs"]
mod geopotential;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/potential_vorticity.rs"]
mod potential_vorticity;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/pressure.rs"]
mod pressure;

use common::assert_f64_roundoff;
use potential_vorticity::PotentialVorticityVolume;

fn field<const N: usize>(scale: f64, offset: f64) -> [f64; N] {
    std::array::from_fn(|i| ((i * i) % 37) as f64 * scale + offset)
}

#[test]
fn matches_frozen_fortran_at_edges_and_interior() {
    let mut pressure = field::<27>(-23.77, 99300.2);
    for (i, value) in pressure.iter_mut().enumerate() {
        *value -= 11773.9 * (i / 9) as f64;
    }
    let volume = PotentialVorticityVolume {
        u: &field::<36>(0.19, -3.4),
        v: &field::<36>(-0.27, 1.1),
        theta: &field::<27>(0.89, 291.2),
        pressure: &pressure,
        map_u: &field::<12>(0.0019, 0.91),
        map_v: &field::<12>(0.0013, 0.94),
        map_mass: &field::<9>(0.0017, 0.93),
        coriolis: &field::<9>(5.32e-7, 8e-5),
        shape: [3, 3, 3],
        spacing: [1193.1, 1004.3],
    };
    for (index, bits) in [
        (0, 0x4025_81d1_4771_0a45),
        (2, 0xc02c_a3c7_9c8e_3cef),
        (4, 0x402d_3635_56f3_ca3b),
        (13, 0xbff3_c821_4a16_32d1),
        (22, 0x4028_407b_ddf1_f6b4),
        (24, 0xc046_ef2a_a317_5ef8),
        (26, 0xc04d_546b_00e2_8d96),
    ] {
        assert_f64_roundoff(volume.at(index), bits, 0.0);
    }
}
