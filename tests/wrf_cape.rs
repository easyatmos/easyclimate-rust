mod common;

use common::{assert_f64_array_roundoff, assert_f64_roundoff};
use std::fmt::Write;
use std::sync::OnceLock;

#[path = "../src/wrf/cape.rs"]
mod cape;
#[allow(dead_code)]
#[path = "../src/wrf/equivalent_potential_temperature.rs"]
mod equivalent_potential_temperature;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[allow(dead_code)]
#[path = "../src/wrf/parallel.rs"]
mod parallel;
#[path = "../src/wrf/precision/mod.rs"]
mod precision;
#[path = "../src/wrf/psadiabatic.rs"]
mod psadiabatic;
#[allow(dead_code)]
#[path = "../src/wrf/temperature.rs"]
mod temperature;

use cape::{
    CapeColumn, CapeFields, CapeState, CapeStateBlock, PressureEndpoint, PressureEndpoints,
    StatePrecision, collect_products,
};
use psadiabatic::{AdiabaticTable, MissingTemperature};

fn fixture_table() -> &'static AdiabaticTable {
    static TABLE: OnceLock<AdiabaticTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let theta: [f64; 150] = std::array::from_fn(|j| 200.0 + 2.0 * j as f64);
        let pressure: [f64; 150] = std::array::from_fn(|i| 1100.0 - 7.0 * i as f64);
        let temperatures = theta.iter().flat_map(|&t| {
            pressure.iter().map(move |&p| {
                if t == 200.0 && p == 1100.0 {
                    1e10
                } else {
                    175.0 + 0.12 * p + 0.07 * (t - 200.0)
                }
            })
        });
        let mut input = "Header\n".repeat(14);
        input.push_str("150 150\n");
        for (index, value) in theta
            .into_iter()
            .chain(pressure)
            .chain(temperatures)
            .enumerate()
        {
            write!(input, "{value:15.7E}").unwrap();
            if index % 5 == 4 {
                input.push('\n');
            }
        }
        AdiabaticTable::parse(&input).unwrap()
    })
}

#[test]
fn parses_the_fixed_width_table_and_preserves_lookup_at_the_edges() {
    let table = fixture_table();
    for (theta, pressure, expected) in [
        (315.0, 788.0, 0x4071_59c2_8f5c_28f6),
        (310.0, 20.0, 0x4059_5829_66c1_640a),
        (496.0, 64.0, 0x4069_6ccc_cccc_cccd),
    ] {
        assert_f64_roundoff(table.temperature(theta, pressure).unwrap(), expected, 0.0);
    }
    let missing = table.temperature(199.0, 1100.0).unwrap_err();
    assert_eq!((missing.theta, missing.pressure), (199.0, 1100.0));
}

#[test]
fn integrates_parcels_in_reference_order_through_lcl_and_zero_crossings() {
    let missing = -9999.0_f64;
    let pressure = [200.0, 350.0, 500.0, 700.0, 850.0, 975.0];
    let height = [11800.0, 8200.0, 5400.0, 3000.0, 1500.0, 180.0];
    let temperature = [210.0, 226.0, 242.0, 264.0, 280.0, 302.0];
    let vapor = [0.0001, 0.0005, 0.001, 0.004, 0.010, 0.021];
    let column = CapeColumn::new(&pressure, &temperature, &vapor, &height);
    let result = column.calculate(fixture_table(), missing).unwrap();
    assert_eq!(result.len(), 6);
    assert_eq!(result[..3], [[0.0; 2], [missing; 2], [missing; 2]]);
    for ([cape, cin], expected) in result[3..].iter().copied().zip([
        0x405b_80a5_6fba_07e8,
        0x4080_bca6_a8d9_c525,
        0x409a_2286_a82d_af6e,
    ]) {
        assert_f64_roundoff(cape, expected, 0.0);
        assert_eq!(cin, 0.1);
    }
}

#[test]
fn selects_the_near_surface_parcel_and_reports_2d_cape_products() {
    let pressure = [250.0, 400.0, 600.0, 700.0, 810.0, 900.0, 960.0];
    let height = [10500.0, 7400.0, 4300.0, 3000.0, 1900.0, 1000.0, 400.0];
    for (temperature, vapor, expected) in [
        (
            [220.0, 240.0, 251.0, 263.0, 275.0, 287.0, 300.0],
            [0.0001, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.017],
            [
                0x408f_a876_bc9d_5d0e,
                0x3fb9_9999_9999_999a,
                0x4089_e587_9b2d_16ba,
                0x4089_e587_9b2d_16ba,
            ],
        ),
        (
            [250.0, 260.0, 270.0, 278.0, 284.0, 288.0, 290.0],
            [0.0001, 0.0005, 0.001, 0.001, 0.003, 0.003, 0.004],
            [
                0xc0c3_8780_0000_0000,
                0xc0c3_8780_0000_0000,
                0x40b6_e911_0c54_f905,
                0x40c3_f100_0000_0000,
            ],
        ),
    ] {
        let column = CapeColumn::new(&pressure, &temperature, &vapor, &height);
        let actual = column
            .calculate_2d(290.0, 975.0, fixture_table(), -9999.0)
            .unwrap();
        for (value, bits) in actual.into_iter().zip(expected) {
            if f64::from_bits(bits) == -9999.0 {
                assert_eq!(value, -9999.0);
            } else {
                assert_f64_roundoff(value, bits, 0.0);
            }
        }
    }
}

#[test]
fn cape_2d_state_uses_reference_pressure_and_height_rounding() {
    let theta = [0.000011, 1., -2., 4., 13., 26., 38.];
    let pressure = [12.5, 11.25, -6., -11.8, 2., 3., -5.75];
    let base_pressure = [96000., 90000., 81000., 70000., 60000., 40000., 25000.];
    let vapor = [0.017, 0.008, 0.004, 0.002, 0.001, 0.0005, 0.0001];
    let geopotential = [
        2903., 4905., 14715., 22563., 36297., 48069., 85000., 110850.,
    ];
    let base_geopotential = [0.25, -0.25, 0.4375, 1.125, -0.3125, -0.125, 0.11, 1.123];
    let single = |value: f64| f64::from(value as f32);
    let theta = theta.map(single);
    let pressure = pressure.map(single);
    let vapor = vapor.map(single);
    let base_geopotential = base_geopotential.map(single);
    let mut state = CapeState {
        theta: &theta,
        pressure: &pressure,
        base_pressure: &base_pressure,
        vapor: &vapor,
        geopotential: &geopotential,
        base_geopotential: &base_geopotential,
        terrain: 290.,
        surface_pressure_pa: 97500.,
    };
    let precision = StatePrecision {
        pressure_f32: true,
        geopotential_f32: true,
    };
    let table = AdiabaticTable::bundled().unwrap();
    let products = state.calculate_2d(precision, true, table, -9999.).unwrap();
    assert_f64_array_roundoff(
        products,
        [
            0x40a1_c7ee_f226_990d,
            0x3fb9_9999_9999_999a,
            0x4082_46e1_8b43_90e4,
            0x4082_46e1_8b43_90e4,
        ],
        0.0,
    );
    let lifted = state.calculate_3d(precision, true, table, -9999.).unwrap();
    assert_f64_array_roundoff(
        lifted[0],
        [0x40a7_187e_ee5f_4d8e, 0x3fb9_9999_9999_999a],
        0.0,
    );
    assert_f64_roundoff(lifted[1][0], 0x4043_a0a7_7fd6_5620, 0.0);
    assert!(lifted[1][1].is_nan());
    assert!(lifted[2..6].iter().flatten().all(|value| value.is_nan()));
    assert_eq!(lifted[6], [0., 0.]);

    let mut fields = CapeFields {
        theta: theta.repeat(2),
        pressure: pressure.repeat(2),
        base_pressure: base_pressure.repeat(2),
        vapor: vapor.repeat(2),
        geopotential: geopotential.repeat(2),
        base_geopotential: base_geopotential.repeat(2),
        terrain: vec![state.terrain; 2],
        surface_pressure_pa: vec![state.surface_pressure_pa; 2],
    };
    let sentinel = 9999.;
    fields.vapor[theta.len()] = sentinel;
    let fields = fields.with_missing(CapeFields {
        vapor: vec![sentinel],
        ..CapeFields::default()
    });
    let endpoints = PressureEndpoints {
        first: PressureEndpoint {
            pressure: pressure[0],
            base_pressure: base_pressure[0],
        },
        last: PressureEndpoint {
            pressure: pressure[6],
            base_pressure: base_pressure[6],
        },
    };
    let block = CapeStateBlock::new(fields, endpoints, theta.len(), precision);
    for (three_dimensional, expected) in [
        (false, products.to_vec()),
        (true, lifted.into_iter().flatten().collect()),
    ] {
        let actual = block
            .calculate(table, -9999., three_dimensional, None)
            .unwrap();
        let (valid_column, missing_column) = actual.split_at(expected.len());
        assert_eq!(
            valid_column.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(missing_column.len(), expected.len());
        assert!(missing_column.iter().all(|value| value.is_nan()));
    }

    state.terrain = f64::NAN;
    assert!(
        state
            .calculate_2d(precision, true, table, -9999.)
            .unwrap()
            .into_iter()
            .all(f64::is_nan)
    );
}

#[test]
fn reports_the_first_column_error_in_logical_order() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for pool in [None, Some(&pool)] {
        let error = collect_products(3, pool, |index| match index {
            0 => Ok([1.]),
            _ => Err(MissingTemperature {
                pressure: 800. + index as f64,
                theta: 300.,
            }),
        })
        .unwrap_err();
        assert_eq!((error.pressure, error.theta), (801., 300.));
    }
}
