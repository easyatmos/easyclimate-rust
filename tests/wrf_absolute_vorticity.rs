mod common;

#[path = "../src/wrf/absolute_vorticity.rs"]
mod absolute_vorticity;

use absolute_vorticity::VorticityPlane;
use common::assert_f64_roundoff;

#[test]
fn matches_frozen_fortran_at_edges_and_interior() {
    let u: [f64; 12] = std::array::from_fn(|i| (i as f64 - 3.0) / 7.0);
    let v: [f64; 12] = std::array::from_fn(|i| (i * i) as f64 / 13.0);
    let map_u: [f64; 12] = std::array::from_fn(|i| 1.0 + i as f64 / 31.0);
    let map_v: [f64; 12] = std::array::from_fn(|i| 1.0 + i as f64 / 19.0);
    let map_mass: [f64; 9] = std::array::from_fn(|i| 1.0 + i as f64 / 23.0);
    let plane = VorticityPlane {
        u: &u,
        v: &v,
        map_u: &map_u,
        map_v: &map_v,
        map_mass: &map_mass,
        coriolis: &[0.00008; 9],
        nx: 3,
        ny: 3,
        dx: 1700.0,
        dy: 2300.0,
    };
    let expected = [
        0xbfee_e51a_f275_8327,
        0x4009_aead_600b_bccc,
        0x4020_215c_5fc7_b09a,
        0x4035_4109_7f0b_a97a,
        0x403a_dc6e_74fa_3f25,
        0x4040_879d_e26c_2d09,
        0x4047_5192_21eb_662b,
        0x404a_c91b_51c3_7019,
        0x404e_84db_0a11_0953,
    ];
    for (index, bits) in expected.into_iter().enumerate() {
        assert_f64_roundoff(plane.at(index), bits, 0.0);
    }
}
