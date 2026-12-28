use super::precision::round_input;
use super::relative_humidity::relative_humidity_percent;
use super::temperature::temperature_kelvin;

const GRAVITY: f64 = 9.81;

pub(super) fn cloud_fraction(
    levels: usize,
    vertical: impl Fn(usize) -> f64,
    humidity: impl Fn(usize) -> f64,
    increasing: bool,
    thresholds: [f64; 3],
    missing: f64,
) -> [f64; 3] {
    let mut boundaries = [0; 3];
    for level in 0..levels {
        let coordinate = vertical(level);
        for (boundary, threshold) in boundaries.iter_mut().zip(thresholds) {
            if (increasing && coordinate < threshold) || (!increasing && coordinate > threshold) {
                *boundary = level + 1;
            }
        }
    }

    let [low, mid, high] = boundaries;
    let mut maxima: [f64; 3] = [0.0; 3];
    for level in 1..=levels {
        let band = if level >= low && level < mid {
            0
        } else if level >= mid && level < high {
            1
        } else if level >= high {
            2
        } else {
            continue;
        };
        maxima[band] = maxima[band].max(humidity(level - 1));
    }
    std::array::from_fn(|band| {
        if boundaries[band] == 0 {
            return missing;
        }
        let (scale, offset) = if band == 2 { (2.5, 1.5) } else { (4.0, 3.0) };
        (scale * maxima[band] / 100.0 - offset).clamp(0.0, 1.0)
    })
}

#[derive(Clone, Copy)]
pub(super) struct CloudField<'a> {
    pub values: &'a [f64],
    pub missing: &'a [f64],
}

impl CloudField<'_> {
    fn valid(self) -> bool {
        self.values
            .iter()
            .all(|value| value.is_finite() && !self.missing.contains(value))
    }
}

pub(super) enum CloudVertical<'a> {
    Pressure,
    Geopotential([CloudField<'a>; 2], bool),
    Height(CloudField<'a>),
}

impl CloudVertical<'_> {
    fn valid(&self) -> bool {
        match *self {
            Self::Pressure => true,
            Self::Geopotential(fields, _) => fields.into_iter().all(CloudField::valid),
            Self::Height(field) => field.valid(),
        }
    }

    fn height(&self, level: usize) -> f64 {
        match *self {
            Self::Geopotential([ph, phb], f32_input) => {
                let geopotential = |k: usize| round_input(ph.values[k] + phb.values[k], f32_input);
                let sum = round_input(geopotential(level) + geopotential(level + 1), f32_input);
                0.5 * sum / GRAVITY
            }
            Self::Height(field) => (field.values[level] * GRAVITY) / GRAVITY,
            Self::Pressure => unreachable!("pressure is read from the mass field"),
        }
    }
}

pub(super) struct CloudFractionColumn<'a> {
    pub mass: [CloudField<'a>; 4],
    pub vertical: CloudVertical<'a>,
    pub terrain: Option<CloudField<'a>>,
}

#[derive(Clone, Copy)]
pub(super) struct CloudFractionOptions {
    pub thresholds: [f64; 3],
    pub missing: f64,
    pub pressure_f32: bool,
    pub humidity_f32: bool,
}

impl CloudFractionColumn<'_> {
    pub(super) fn fractions(&self, options: CloudFractionOptions) -> [f64; 3] {
        if !self.mass.into_iter().all(CloudField::valid)
            || !self.vertical.valid()
            || self.terrain.is_some_and(|field| !field.valid())
        {
            return [f64::NAN; 3];
        }
        let [p, pb, theta, vapor] = self.mass.map(|field| field.values);
        let pressure = |k: usize| round_input(p[k] + pb[k], options.pressure_f32);
        let humidity = |k: usize| {
            let pressure = pressure(k);
            let temperature = round_input(
                temperature_kelvin(pressure, theta[k] + 300.0),
                options.pressure_f32,
            );
            round_input(
                relative_humidity_percent(vapor[k], pressure, temperature),
                options.humidity_f32,
            )
        };
        let uses_height = !matches!(self.vertical, CloudVertical::Pressure);
        let vertical = |k| {
            if uses_height {
                let height = self.vertical.height(k);
                self.terrain
                    .map_or(height, |field| height - field.values[0])
            } else {
                pressure(k)
            }
        };
        let single_precision_output = !uses_height && options.pressure_f32;
        let missing = round_input(options.missing, single_precision_output);
        cloud_fraction(
            p.len(),
            vertical,
            humidity,
            uses_height,
            options.thresholds,
            missing,
        )
        .map(|value| {
            let value = round_input(value, single_precision_output);
            if value == missing
                || (missing.is_finite() && (value - missing).abs() <= 1e-8 + 1e-5 * missing.abs())
            {
                f64::NAN
            } else {
                value
            }
        })
    }
}
