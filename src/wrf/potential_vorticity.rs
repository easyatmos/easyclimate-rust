use super::absolute_vorticity::VorticityPlane;
use super::geopotential::GRAVITY;
use super::precision::round_input;
use super::pressure::full_pressure;

pub(super) struct PotentialVorticityVolume<'a> {
    pub u: &'a [f64],
    pub v: &'a [f64],
    pub theta: &'a [f64],
    pub pressure: &'a [f64],
    pub map_u: &'a [f64],
    pub map_v: &'a [f64],
    pub map_mass: &'a [f64],
    pub coriolis: &'a [f64],
    pub shape: [usize; 3],
    pub spacing: [f64; 2],
}

impl PotentialVorticityVolume<'_> {
    pub(super) fn at(&self, index: usize) -> f64 {
        let [nz, ny, nx] = self.shape;
        let [dx, dy] = self.spacing;
        let plane_size = ny * nx;
        let u_size = ny * (nx + 1);
        let v_size = (ny + 1) * nx;
        let (level, point) = (index / plane_size, index % plane_size);
        let (y, x) = (point / nx, point % nx);
        let (below, above) = neighbors(level, nz);
        let (south, north) = neighbors(y, ny);
        let (west, east) = neighbors(x, nx);

        let vorticity = VorticityPlane {
            u: &self.u[level * u_size..(level + 1) * u_size],
            v: &self.v[level * v_size..(level + 1) * v_size],
            map_u: self.map_u,
            map_v: self.map_v,
            map_mass: self.map_mass,
            coriolis: self.coriolis,
            nx,
            ny,
            dx,
            dy,
        };
        let avort = vorticity.unscaled_at(point);
        let lower = below * plane_size + point;
        let upper = above * plane_size + point;
        let dp = self.pressure[upper] - self.pressure[lower];
        let u_lower = below * u_size + y * (nx + 1) + x;
        let u_upper = above * u_size + y * (nx + 1) + x;
        let v_lower = below * v_size + point;
        let v_upper = above * v_size + point;
        let dudp = 0.5
            * (self.u[u_upper] + self.u[u_upper + 1] - self.u[u_lower] - self.u[u_lower + 1])
            / dp;
        let dvdp = 0.5
            * (self.v[v_upper] + self.v[v_upper + nx] - self.v[v_lower] - self.v[v_lower + nx])
            / dp;
        let dthdp = (self.theta[upper] - self.theta[lower]) / dp;
        let level_start = level * plane_size;
        let dthdx = (self.theta[level_start + y * nx + east]
            - self.theta[level_start + y * nx + west])
            / ((east - west) as f64 * dx)
            * self.map_mass[point];
        let dthdy = (self.theta[level_start + north * nx + x]
            - self.theta[level_start + south * nx + x])
            / ((north - south) as f64 * dy)
            * self.map_mass[point];

        // Match the frozen arm64 evaluation of the two fused terms and PVU scaling.
        let term = avort.mul_add(dthdp, -(dvdp * dthdx));
        let term = dudp.mul_add(dthdy, term);
        ((term * GRAVITY) * -10000.0) * 100.0
    }
}

fn neighbors(index: usize, size: usize) -> (usize, usize) {
    (index.saturating_sub(1), (index + 1).min(size - 1))
}

pub(super) fn prepare_state(
    theta: &mut [f64],
    pressure: &mut [f64],
    base_pressure: &[f64],
    [theta_f32, pressure_f32]: [bool; 2],
) {
    for value in theta {
        *value = round_input(*value + 300.0, theta_f32);
    }
    for (value, &base) in pressure.iter_mut().zip(base_pressure) {
        *value = full_pressure(*value, Some(base), None, [pressure_f32, false]);
    }
}
