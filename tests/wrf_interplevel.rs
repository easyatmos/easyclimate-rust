mod common;

#[path = "../src/wrf/interplevel.rs"]
mod interplevel;
#[allow(dead_code)]
#[path = "../src/wrf/missing/mod.rs"]
mod missing;
#[allow(dead_code)]
#[path = "../src/wrf/parallel.rs"]
mod parallel;

use common::assert_f64_roundoff;
use interplevel::{
    Interplevel, VerticalOrder, interpolate_column, interpolate_columns, level_is_descending,
};

use missing::float_with_missing;

const MISSING: f64 = -9999.0;

fn interpolate(field: &[f64], vertical: &[f64], first_column: &[f64], target: f64) -> f64 {
    let order =
        VerticalOrder::from_endpoints(first_column[0], first_column[first_column.len() - 1]);
    interpolate_column::<false>(
        field.len(),
        |k| field[k],
        |k| vertical[k],
        order,
        target,
        MISSING,
    )
}

#[test]
fn matches_the_reference_interpolation_between_samples() {
    let result = interpolate(&[75.3, 114.7], &[0.0, 19.0], &[0.0, 19.0], 9.0);
    assert_f64_roundoff(result, 0x4057_7da4_6102_b1db, 0.0);
}

#[test]
fn scans_from_the_top_using_the_first_columns_order() {
    let field = [0.0, 20.0, 40.0, 60.0];
    let ascending = [0.0, 20.0, 0.0, 20.0];
    let descending = [20.0, 0.0, 20.0, 0.0];
    assert_eq!(interpolate(&field, &ascending, &ascending, 10.0), 50.0);
    assert_eq!(interpolate(&field, &descending, &descending, 10.0), 50.0);
    let grid = Interplevel::new(
        &[0.0, 0.0, 20.0, 20.0, 40.0, 40.0, 60.0, 60.0],
        &[20.0, 0.0, 0.0, 20.0, 20.0, 0.0, 0.0, 20.0],
        2,
        4,
    );
    assert_eq!(grid.at(0, 10.0, MISSING), 50.0);
    assert_eq!(grid.at(1, 10.0, MISSING), 30.0);
}

#[test]
fn requires_strict_brackets_and_preserves_the_fill_bits() {
    let field = [30.0, 66.0, 101.0];
    let vertical = [100.0, 200.0, 300.0];
    for target in [99.0, 100.0, 200.0, 300.0, 301.0, f64::NAN] {
        let result = interpolate(&field, &vertical, &vertical, target);
        assert_eq!(result.to_bits(), MISSING.to_bits(), "target {target}");
    }
    assert_eq!(interpolate(&field, &vertical, &vertical, 150.0), 48.0);
    let fill = f64::from_bits(0x7ff8_0000_0000_0123);
    let result = interpolate_column::<false>(
        1,
        |_| 3.0,
        |_| 5.0,
        VerticalOrder::from_endpoints(5.0, 5.0),
        5.0,
        fill,
    );
    assert_eq!(result.to_bits(), fill.to_bits());
    let negative_zero = interpolate(&[-0.0, -0.0], &[0.0, 2.0], &[0.0, 2.0], 1.0);
    assert_eq!(negative_zero.to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn normalizes_missing_samples_before_deciding_order_or_bracketing() {
    let sentinel = 9999.0;
    let missing = [sentinel];
    assert!(!level_is_descending(sentinel, 3.0, &missing));
    let vertical = [0.0, 2.0, sentinel, 4.0];
    let field = [10.0, sentinel, 100.0, 110.0];
    let interpolate = |target| {
        interpolate_column::<false>(
            field.len(),
            |k| float_with_missing(field[k], &missing),
            |k| float_with_missing(vertical[k], &missing),
            VerticalOrder::Ascending,
            target,
            MISSING,
        )
    };
    assert!(interpolate(1.0).is_nan());
    assert_eq!(interpolate(3.0).to_bits(), MISSING.to_bits());
}

#[test]
fn interpolates_target_blocks_in_grid_and_column_layouts() {
    let grid = Interplevel::new(
        &[0., 100., 20., 120., 40., 140., 60., 160.],
        &[20., 0., 0., 20., 20., 0., 0., 20.],
        2,
        4,
    );
    let targets = [10., 0.];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for pool in [None, Some(&pool)] {
        assert_eq!(
            grid.interpolate_targets(&targets, MISSING, pool),
            [50., 130., MISSING, MISSING]
        );
        let field = vec![0., 20., 40., 60., 100., 120., 140., 160.];
        let vertical = vec![20., 0., 20., 0., 0., 20., 0., 20.];
        let result = interpolate_columns(
            [field.clone(), vertical.clone()],
            [vec![], vec![]],
            4,
            &targets,
            &[true, true],
            pool,
        );
        assert_eq!([result[0], result[2]], [50., 130.]);
        assert!(result[1].is_nan() && result[3].is_nan());
        let result = interpolate_columns(
            [field, vertical],
            [vec![160.], vec![]],
            4,
            &targets,
            &[true, false],
            pool,
        );
        assert_eq!(result[0], 50.);
        assert!(result[1..].iter().all(|value| value.is_nan()));
    }
}
