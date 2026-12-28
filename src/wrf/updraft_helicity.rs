#[derive(Clone, Copy)]
pub(super) struct UpdraftOptions {
    pub(super) spacing: [f64; 2],
    pub(super) bounds: [f64; 2],
    pub(super) single_precision: [bool; 3],
}

pub(super) struct UpdraftGrid<'a> {
    shape: [usize; 3],
    ph: &'a [f64],
    phb: &'a [f64],
    map_factor: &'a [f64],
    u: &'a [f64],
    v: &'a [f64],
    w: &'a [f64],
}

impl<'a> UpdraftGrid<'a> {
    pub(super) fn new(shape: [usize; 3], [ph, phb, map_factor, u, v, w]: [&'a [f64]; 6]) -> Self {
        Self {
            shape,
            ph,
            phb,
            map_factor,
            u,
            v,
            w,
        }
    }

    pub(super) fn at(&self, index: usize, options: UpdraftOptions) -> f64 {
        let [nz, ny, nx] = self.shape;
        let (y, x) = (index / nx, index % nx);
        if x == 0 || x + 2 >= nx || y == 0 || y + 2 >= ny {
            return 0.0;
        }
        let surface = ny * nx;
        let [height_f32, u_f32, v_f32] = options.single_precision;
        let height = |k| {
            let flat = k * surface + index;
            round_input(self.ph[flat] + self.phb[flat], height_f32) / GRAVITY
        };
        let w = |k| self.w[k * surface + index];
        let origin = height(1);
        let limits = options.bounds.map(|height| origin + height);
        let wmean = integrate(nz, limits, height, w) / (options.bounds[1] - options.bounds[0]);
        if wmean.is_nan() {
            return f64::NAN;
        }
        if wmean <= 0.0 {
            return 0.0;
        }
        let [dx, dy] = options
            .spacing
            .map(|spacing| 2.0 * spacing * self.map_factor[index]);
        let mass_height = |k| {
            if k == 0 {
                0.0
            } else {
                0.5 * (height(k) + height(k + 1))
            }
        };
        let helicity = |k| {
            if k == 0 {
                return 0.0;
            }
            let u = |y| {
                let start = (k * ny + y) * (nx + 1) + x;
                0.5 * round_input(self.u[start] + self.u[start + 1], u_f32)
            };
            let v = |x| {
                let start = (k * (ny + 1) + y) * nx + x;
                0.5 * round_input(self.v[start] + self.v[start + nx], v_f32)
            };
            0.5 * (w(k) + w(k + 1)) * ((v(x + 1) - v(x - 1)) / dx - (u(y + 1) - u(y - 1)) / dy)
        };
        integrate(nz, limits, mass_height, helicity)
    }
}

fn integrate(
    nz: usize,
    [bottom, top]: [f64; 2],
    height: impl Fn(usize) -> f64,
    value: impl Fn(usize) -> f64,
) -> f64 {
    // Exhausting the reference search uses the interval immediately above it.
    let find = |target| (1..nz - 3).find(|&k| height(k) > target).unwrap_or(nz - 3);
    let bottom_level = find(bottom);
    let top_level = find(top);
    let interpolate = |level, target| {
        let upper = height(level);
        let weight = (upper - target) / (upper - height(level - 1));
        weight * value(level - 1) + (1.0 - weight) * value(level)
    };
    let mut integral = (0.5 * (value(bottom_level) + interpolate(bottom_level, bottom)))
        * (height(bottom_level) - bottom);
    for level in bottom_level + 1..top_level {
        let average = 0.5 * (value(level) + value(level - 1));
        integral = average.mul_add(height(level) - height(level - 1), integral);
    }
    let average = 0.5 * (interpolate(top_level, top) + value(top_level - 1));
    average.mul_add(top - height(top_level - 1), integral)
}
use super::geopotential::GRAVITY;
use super::precision::round_input;
