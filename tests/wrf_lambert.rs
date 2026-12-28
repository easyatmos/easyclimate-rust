mod common;
#[path = "../src/wrf/lambert.rs"]
mod lambert;

use common::assert_f64_roundoff;
use lambert::Lambert;

#[test]
fn gallery_points_match_reference_in_both_directions() {
    let projection = Lambert::new(
        [30.0, 60.0],
        -98.0,
        [28.171_279_907_226_563, -93.648_925_781_25],
        [1.0, 1.0],
        30000.0,
    );
    for (x, y, latlon, grid) in [
        (
            400.0,
            200.0,
            [0xc01e_b521_eb99_b56a, 0x402f_3c0e_202e_b3e0],
            [0x4078_ffff_ffff_ffff, 0x4068_ffff_ffff_fffd],
        ),
        (
            105.0,
            205.0,
            [0x4050_08b7_9854_23ff, 0xc021_552a_3c61_b7c0],
            [0x405a_4000_0000_0001, 0x4069_a000_0000_0002],
        ),
        (
            22.5,
            33.5,
            [0x4042_4ca7_44a6_7f66, 0xc055_5203_e1d6_0d18],
            [0x4036_8000_0000_0007, 0x4040_c000_0000_0000],
        ),
        (
            0.0,
            0.0,
            [0x403c_2bd9_0000_0001, 0xc057_6988_0000_0000],
            [0xbcb0_0000_0000_0000, 0x3d0f_0000_0000_0000],
        ),
    ] {
        let coordinates = projection.to_latlon(x + 1.0, y + 1.0);
        // Use the angular and grid scales to account for cancellation near zero.
        for (coordinate, expected_bits) in coordinates.into_iter().zip(latlon) {
            assert_f64_roundoff(coordinate, expected_bits, 180.0);
        }
        let [lat, lon] = coordinates;
        let [j, i] = projection.to_grid(lat, lon);
        for (coordinate, expected_bits) in [i - 1.0, j - 1.0].into_iter().zip(grid) {
            assert_f64_roundoff(coordinate, expected_bits, 400.0);
        }
    }
}

#[test]
fn the_pole_returns_the_standard_meridian() {
    let projection = Lambert::new([30.0, 60.0], -98.0, [90.0, -98.0], [1.0, 1.0], 30000.0);
    assert_eq!(projection.to_latlon(1.0, 1.0), [90.0, -98.0]);
}
