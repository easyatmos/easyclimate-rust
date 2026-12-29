use std::f64::consts::PI;

use super::geopotential::GRAVITY;
use super::precision::round_input;

pub(super) fn helicity_from_state(
    profiles: [&[f64]; 5],
    surface: [f64; 2],
    input_missing: &[Vec<f64>; 7],
    top: f64,
    winds_f32: [bool; 2],
) -> f64 {
    if profiles
        .into_iter()
        .chain(surface.iter().map(std::slice::from_ref))
        .zip(input_missing)
        .any(|(values, missing)| {
            values
                .iter()
                .any(|value| !value.is_finite() || missing.contains(value))
        })
    {
        return f64::NAN;
    }
    let [u_left, u_right, v_left, v_right, geopt] = profiles;
    let [terrain, latitude] = surface;
    let u = destagger(u_left, u_right, winds_f32[0]);
    let v = destagger(v_left, v_right, winds_f32[1]);
    let height: Vec<_> = geopt.iter().map(|value| value / GRAVITY).collect();
    HelicityColumn {
        u: &u,
        v: &v,
        height: &height,
        terrain,
        latitude,
    }
    .integrate(top)
}

fn destagger(left: &[f64], right: &[f64], single_precision: bool) -> Vec<f64> {
    left.iter()
        .zip(right)
        .map(|(left, right)| round_input(left + right, single_precision) * 0.5)
        .collect()
}

pub(super) struct HelicityColumn<'a> {
    pub(super) u: &'a [f64],
    pub(super) v: &'a [f64],
    pub(super) height: &'a [f64],
    pub(super) terrain: f64,
    pub(super) latitude: f64,
}

impl HelicityColumn<'_> {
    pub(super) fn integrate(&self, top: f64) -> f64 {
        let last_interval = self.height.len().saturating_sub(1);
        let mut integration_end = None;
        let mut mean_start = None;
        let mut mean_end = last_interval.saturating_sub(1);
        for level in 0..last_interval {
            let agl = self.height[level] - self.terrain;
            if agl > 10_000.0 {
                mean_end = level;
                break;
            }
            if agl > top {
                integration_end.get_or_insert(level);
            }
            if agl > 3_000.0 {
                mean_start.get_or_insert(level);
            }
        }
        let Some(end) = integration_end else {
            return f64::NAN;
        };
        if end == 0 {
            return -0.0;
        }
        let Some(start) = mean_start else {
            return f64::NAN;
        };
        let (storm_u, storm_v) = self.storm_motion(start, mean_end);
        let mut helicity = 0.0;
        for level in 1..=end {
            let u = self.u[level];
            let v = self.v[level];
            let du = u - self.u[level - 1];
            let dv = v - self.v[level - 1];
            let cross = (u + storm_u) * dv;
            // The frozen reference fuses pairs of intervals and uses a scalar tail.
            helicity += if level <= end - end % 2 {
                (-du).mul_add(v + storm_v, cross)
            } else {
                cross - (v + storm_v) * du
            };
        }
        -helicity
    }

    fn storm_motion(&self, start: usize, end: usize) -> (f64, f64) {
        let mut depth = 0.0;
        let mut weighted_u = 0.0;
        let mut weighted_v = 0.0;
        for level in start..=end {
            let next = level + 1;
            let interval = self.height[next] - self.height[level];
            depth += interval;
            weighted_u = (0.5 * interval).mul_add(self.u[next] + self.u[level], weighted_u);
            weighted_v = (0.5 * interval).mul_add(self.v[next] + self.v[level], weighted_v);
        }
        let mean_u = weighted_u / depth;
        let mean_v = weighted_v / depth;
        let speed = 0.75 * mean_u.mul_add(mean_u, mean_v * mean_v).sqrt();
        let direction = if mean_u == 0.0 && mean_v == 0.0 {
            0.0
        } else {
            (180.0 / PI) * (PI + mean_u.atan2(mean_v))
        };
        let mut angle = direction + if self.latitude >= 0.0 { 30.0 } else { -30.0 };
        if angle > 360.0 {
            angle -= 360.0;
        }
        let radians = angle * (PI / 180.0);
        (speed * storm_sine(radians), speed * radians.cos())
    }
}

// Keep libm calls separate: LLVM's combined Darwin sine/cosine differs
// from the frozen Fortran build's complex exponential on some angles.
#[inline(never)]
fn storm_sine(radians: f64) -> f64 {
    radians.sin()
}
