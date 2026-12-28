mod common;

#[path = "../src/wrf/smoothing.rs"]
mod smoothing;

use common::assert_f64_roundoff;
use smoothing::Smoother;

#[test]
fn preserves_pass_snapshots_boundaries_and_missing_neighbors() {
    const MISSING: f64 = -9999.0;
    let mut field = [
        0.0, 8.0, 0.0, 4.0, 12.0, 11.0, 3.0, 2.0, 7.0, 4.0, 21.0, 12.0, 5.0, MISSING, 1.0, 9.0,
        18.0, 6.0, 10.0, 7.0,
    ];
    let original = field;
    let smoother = Smoother::new(4, 5, MISSING, 0.7);
    for _ in 0..3 {
        let snapshot = field;
        field = std::array::from_fn(|index| smoother.at(&snapshot, index));
    }
    for (index, bits) in [
        (5, 0x4023_3d06_43f3_62a3),
        (6, 0x4013_e0df_6038_6a80),
        (9, 0x4032_8215_6345_e060),
        (10, 0x4021_88f8_b93e_e886),
        (14, 0x4011_531f_0438_0808),
    ] {
        assert_f64_roundoff(field[index], bits, 0.0);
    }
    assert_eq!(field[13].to_bits(), MISSING.to_bits());
    for index in [0, 4, 8, 12, 16, 3, 7, 11, 15, 19, 1, 2, 17, 18] {
        assert_eq!(field[index].to_bits(), original[index].to_bits());
    }
}
