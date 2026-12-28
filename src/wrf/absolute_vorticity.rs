pub(super) struct VorticityPlane<'a> {
    pub u: &'a [f64],
    pub v: &'a [f64],
    pub map_u: &'a [f64],
    pub map_v: &'a [f64],
    pub map_mass: &'a [f64],
    pub coriolis: &'a [f64],
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub dy: f64,
}

impl VorticityPlane<'_> {
    pub(super) fn at(&self, index: usize) -> f64 {
        self.unscaled_at(index) * 1.0e5
    }

    pub(super) fn unscaled_at(&self, index: usize) -> f64 {
        let (y, x) = (index / self.nx, index % self.nx);
        let (south, north) = (y.saturating_sub(1), (y + 1).min(self.ny - 1));
        let (west, east) = (x.saturating_sub(1), (x + 1).min(self.nx - 1));
        let dx = (east - west) as f64 * self.dx;
        let dy = (north - south) as f64 * self.dy;
        let map_squared = self.map_mass[index] * self.map_mass[index];
        let u = |row, col| {
            let i = row * (self.nx + 1) + col;
            self.u[i] / self.map_u[i]
        };
        let v = |row, col| {
            let i = row * self.nx + col;
            self.v[i] / self.map_v[i]
        };
        let dudy = 0.5 * (u(north, x) + u(north, x + 1) - u(south, x) - u(south, x + 1)) / dy;
        let dvdx =
            0.5 * (v(y, east) + v(y + 1, east) - v(y, west) - v(y + 1, west)) / dx * map_squared;
        // The frozen arm64 build fuses the final U scaling with subtraction.
        (-dudy).mul_add(map_squared, dvdx) + self.coriolis[index]
    }
}
