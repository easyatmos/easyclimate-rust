pub(super) struct MonotonicColumn {
    split: usize,
    increasing: bool,
    delta: f64,
}

impl MonotonicColumn {
    pub(super) fn new(
        levels: usize,
        pressure_hpa: impl Fn(usize) -> f64,
        increasing: bool,
        delta: f64,
    ) -> Self {
        let split = (0..levels - 1)
            .find(|&k| pressure_hpa(k) <= 300.0)
            .unwrap_or(levels - 2);
        Self {
            split,
            increasing,
            delta,
        }
    }

    pub(super) fn at(&self, k: usize, value: impl Fn(usize) -> f64) -> f64 {
        let below_split = k <= self.split;
        let neighbor = if below_split { k + 1 } else { k - 1 };
        if self.increasing == below_split {
            value(k).min(value(neighbor) + self.delta)
        } else {
            value(k).max(value(neighbor) - self.delta)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InterpolationError {
    LogOfZero,
    CollapsedBracket,
}

impl InterpolationError {
    pub(super) fn message(self) -> &'static str {
        match self {
            Self::LogOfZero => "Pres=0.  Unable to take log of 0.",
            Self::CollapsedBracket => "bad difference in vcp's",
        }
    }
}

pub(super) struct ThermalInterpolation {
    missing: f64,
    extrapolate: bool,
    logarithmic: bool,
}

impl ThermalInterpolation {
    pub(super) fn new(missing: f64, extrapolate: bool, logarithmic: bool) -> Self {
        Self {
            missing,
            extrapolate,
            logarithmic,
        }
    }

    pub(super) fn at(
        &self,
        levels: usize,
        value: impl Fn(usize) -> f64,
        coordinate: impl Fn(usize) -> f64,
        target: f64,
    ) -> Result<f64, InterpolationError> {
        for k in (1..levels).rev() {
            let top = coordinate(k);
            let bottom = coordinate(k - 1);
            if (top <= target && target <= bottom) || (bottom <= target && target <= top) {
                let (top_value, bottom_value) = (value(k), value(k - 1));
                if top_value == self.missing || bottom_value == self.missing {
                    return Ok(self.missing);
                }
                let (target_coord, top_coord, bottom_coord) = if self.logarithmic {
                    if target == 0.0 {
                        return Err(InterpolationError::LogOfZero);
                    }
                    (target.ln(), top.ln(), bottom.ln())
                } else {
                    (target, top, bottom)
                };
                if target_coord == self.missing {
                    break;
                }
                let difference = bottom_coord - top_coord;
                if difference == 0.0 {
                    return Err(InterpolationError::CollapsedBracket);
                }
                return Ok(
                    (target_coord - top_coord) * (bottom_value - top_value) / difference
                        + top_value,
                );
            }
        }

        if !self.extrapolate {
            return Ok(self.missing);
        }
        let top = coordinate(levels - 1);
        let difference = top - coordinate(0);
        let sign = f64::from((difference / difference.abs()).round() as i32);
        if sign * target >= sign * top {
            Ok(value(levels - 1))
        } else {
            Ok(value(0))
        }
    }
}
