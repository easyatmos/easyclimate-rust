const REFERENCE_PRESSURE_PA: f64 = 100_000.0;
pub(super) const DRY_AIR_EXPONENT: f64 = 287.0 / 1004.5;

pub(super) fn temperature_kelvin(pressure_pa: f64, theta: f64) -> f64 {
    (pressure_pa / REFERENCE_PRESSURE_PA).powf(DRY_AIR_EXPONENT) * theta
}
