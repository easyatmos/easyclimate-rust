use std::f64::consts::PI;

const EARTH_RADIUS_M: f64 = 6_370_000.0;
const RAD_PER_DEG: f64 = PI / 180.0;
const DEG_PER_RAD: f64 = 180.0 / PI;

pub(super) struct Lambert {
    standard_lon: f64,
    true_latitudes: [f64; 2],
    hemisphere: f64,
    cone: f64,
    earth_radius_grid: f64,
    radius_scale: f64,
    true_latitude_tangent: f64,
    pole_i: f64,
    pole_j: f64,
}

impl Lambert {
    pub(super) fn new(
        [true_lat_1, true_lat_2]: [f64; 2],
        standard_lon: f64,
        [reference_lat, reference_lon]: [f64; 2],
        [known_i, known_j]: [f64; 2],
        dx: f64,
    ) -> Self {
        let true_lat_2 = if true_lat_2.abs() > 90.0 {
            true_lat_1
        } else {
            true_lat_2
        };
        let hemisphere = if true_lat_1 < 0.0 { -1.0 } else { 1.0 };
        let cone = cone_factor(true_lat_1, true_lat_2);
        let earth_radius_grid = EARTH_RADIUS_M / dx;
        let radius_scale = earth_radius_grid * (true_lat_1 * RAD_PER_DEG).cos() / cone;
        let true_latitude_tangent = half_colatitude_tangent(true_lat_1, hemisphere);
        let reference_radius = radius_scale
            * (half_colatitude_tangent(reference_lat, hemisphere) / true_latitude_tangent)
                .powf(cone);
        let reference_angle = cone * (cut_zone(reference_lon - standard_lon) * RAD_PER_DEG);
        let (reference_sin, reference_cos) = reference_angle.sin_cos();
        let pole_i = known_i.mul_add(hemisphere, -(hemisphere * reference_radius * reference_sin));
        let pole_j = known_j.mul_add(hemisphere, reference_radius * reference_cos);
        Self {
            standard_lon,
            true_latitudes: [true_lat_1, true_lat_2],
            hemisphere,
            cone,
            earth_radius_grid,
            radius_scale,
            true_latitude_tangent,
            pole_i,
            pole_j,
        }
    }

    pub(super) fn to_grid(&self, latitude: f64, longitude: f64) -> [f64; 2] {
        let radius = self.radius_scale
            * (half_colatitude_tangent(latitude, self.hemisphere) / self.true_latitude_tangent)
                .powf(self.cone);
        let angle = self.cone * (cut_zone(longitude - self.standard_lon) * RAD_PER_DEG);
        let (sin, cos) = angle.sin_cos();
        let i = (self.hemisphere * radius).mul_add(sin, self.pole_i);
        let j = (-radius).mul_add(cos, self.pole_j);
        [self.hemisphere * j, self.hemisphere * i]
    }

    pub(super) fn to_latlon(&self, i: f64, j: f64) -> [f64; 2] {
        let x = i.mul_add(self.hemisphere, -self.pole_i);
        let y = (-j).mul_add(self.hemisphere, self.pole_j);
        let radius_squared = x.mul_add(x, y * y);
        if radius_squared == 0.0 {
            return [self.hemisphere * 90.0, cut_zone(self.standard_lon)];
        }
        let radius = radius_squared.sqrt() / self.earth_radius_grid;
        let longitude =
            self.standard_lon + DEG_PER_RAD * (self.hemisphere * x).atan2(y) / self.cone;
        let [chi1, chi2] = self
            .true_latitudes
            .map(|latitude| (-latitude).mul_add(self.hemisphere, 90.0) * RAD_PER_DEG);
        let ratio = if chi1 == chi2 {
            radius / chi1.tan()
        } else {
            radius * self.cone / chi1.sin()
        };
        let chi = 2.0 * (ratio.powf(1.0 / self.cone) * (chi1 * 0.5).tan()).atan();
        let latitude = (-chi).mul_add(DEG_PER_RAD, 90.0) * self.hemisphere;
        [latitude, cut_zone((longitude + 360.0) % 360.0)]
    }
}

fn cone_factor(true_lat_1: f64, true_lat_2: f64) -> f64 {
    if (true_lat_1 - true_lat_2).abs() > 0.1 {
        let log_cos = |latitude: f64| (latitude * RAD_PER_DEG).cos().ln();
        let log_tan = |latitude: f64| half_colatitude_tangent(latitude.abs(), 1.0).ln();
        (log_cos(true_lat_1) - log_cos(true_lat_2)) / (log_tan(true_lat_1) - log_tan(true_lat_2))
    } else {
        (true_lat_1.abs() * RAD_PER_DEG).sin()
    }
}

fn half_colatitude_tangent(latitude: f64, hemisphere: f64) -> f64 {
    ((90.0 * hemisphere - latitude) * RAD_PER_DEG * 0.5).tan()
}

fn cut_zone(mut delta: f64) -> f64 {
    if delta > 180.0 {
        delta -= 360.0;
    }
    if delta < -180.0 {
        delta += 360.0;
    }
    delta
}
