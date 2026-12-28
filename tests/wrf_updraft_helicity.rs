mod common;

#[allow(dead_code)]
#[path = "../src/wrf/geopotential.rs"]
mod geopotential;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/updraft_helicity.rs"]
mod updraft_helicity;

use common::assert_f64_roundoff;
use updraft_helicity::{UpdraftGrid, UpdraftOptions};

#[test]
fn matches_frozen_updraft_integration_and_boundaries() {
    let heights = [
        5., 110.25, 800.125, 1800.75, 2900.375, 4100.625, 5300.875, 6800.5, 9200.25, 12000.,
    ];
    let w = [0.8, 1.1, 1.37, 2.64, 3.81, 4.33, 3.59, 2.7, 1.5, 0.5];
    let (nz, ny, nx) = (heights.len() - 1, 4, 5);
    let phase = |k: usize, y: usize, x: usize| 0.31 * y as f64 + 0.27 * x as f64 + k as f64 * 1.17;
    let vphase = |k: usize, y: usize, x: usize| 1.53 * x as f64 - 0.41 * y as f64 + k as f64 * 0.63;
    let u = volume(nz, ny, nx + 1, phase);
    let v = volume(nz, ny + 1, nx, vphase);
    let w = volume(
        nz + 1,
        ny,
        nx,
        |k, y, x| {
            if (y, x) == (1, 2) { -w[k] } else { w[k] }
        },
    );
    let ph = volume(nz + 1, ny, nx, |k, _, _| heights[k] * 9.81);
    let phb = vec![0.0; ph.len()];
    let mapf = vec![1.0305; ny * nx];
    let grid = UpdraftGrid::new([nz, ny, nx], [&ph, &phb, &mapf, &u, &v, &w]);

    for (bottom, top, expected) in [
        (2000., 5000., 0x402c_7853_2cc8_6d08),
        (1250.3, 3365.75, 0x4020_e357_0044_39dc),
        (21.25, 80.5, 0x3fd8_b172_34dd_b272),
        (5800.25, 7300.5, 0x4026_86d2_b4c3_2137),
    ] {
        let options = UpdraftOptions {
            spacing: [970.3, 1100.7],
            bounds: [bottom, top],
            single_precision: [false; 3],
        };
        for index in 0..ny * nx {
            let value = grid.at(index, options);
            if index == nx + 1 {
                assert_f64_roundoff(value, expected, 0.0);
            } else {
                assert_eq!(value, 0.0, "index={index}, bounds={bottom}/{top}");
            }
        }
    }
}

fn volume(nz: usize, ny: usize, nx: usize, value: impl Fn(usize, usize, usize) -> f64) -> Vec<f64> {
    let mut result = Vec::with_capacity(nz * ny * nx);
    for k in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                result.push(value(k, y, x));
            }
        }
    }
    result
}
