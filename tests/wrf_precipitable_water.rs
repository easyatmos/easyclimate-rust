#![allow(dead_code)]

mod common;

#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[path = "../src/wrf/geopotential.rs"]
mod geopotential;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[path = "../src/wrf/precipitable_water.rs"]
mod precipitable_water;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/pressure.rs"]
mod pressure;
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use common::assert_f64_roundoff;
use precipitable_water::precipitable_water;

#[test]
fn matches_frozen_interface_heights_and_bottom_up_sum() {
    let single = |value: f32| f64::from(value);
    let theta = [1.57, 4.7, 15.43].map(single);
    let p = [1000.012, 221.135, -1730.12].map(single);
    let pb = [91320.125, 89139.3, 76218.2].map(single);
    let vapor = [0.01223, 0.00551, 0.00103].map(single);
    let ph = [66.199, 61.89, 35.14, 16.7].map(single);
    let phb = [120.49, 3171.23, 11214.9, 21231.5].map(single);
    let total = precipitable_water([&theta, &p, &pb, &vapor], [&ph, &phb], [true; 3]);
    assert_f64_roundoff(total, 0x4023_941d_bf18_2e19, 0.0);
}
