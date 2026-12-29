pub(super) struct Smoother {
    nx: usize,
    ny: usize,
    missing: f64,
    center_multiplier: f64,
    coefficient: f64,
}

impl Smoother {
    pub(super) fn new(nx: usize, ny: usize, missing: f64, center_weight: f64) -> Self {
        Self {
            nx,
            ny,
            missing,
            center_multiplier: center_weight / 2.0,
            coefficient: 1.0 / (4.0 + center_weight),
        }
    }

    pub(super) fn at(&self, snapshot: &[f64], index: usize) -> f64 {
        let center = snapshot[index];
        let x = index % self.nx;
        let y = index / self.nx;
        if x == 0 || y == 0 || x + 1 == self.nx || y + 1 == self.ny {
            return center;
        }
        let mut value = center;
        if let Some(sum) = self.axis_sum(snapshot, index, self.nx) {
            value = self.coefficient * sum;
        }
        if let Some(sum) = self.axis_sum(snapshot, index, 1) {
            value = self.coefficient.mul_add(sum, value);
        }
        value
    }

    fn axis_sum(&self, snapshot: &[f64], index: usize, stride: usize) -> Option<f64> {
        let [lower, center, upper] = [
            snapshot[index - stride],
            snapshot[index],
            snapshot[index + stride],
        ];
        if [lower, center, upper].contains(&self.missing) {
            return None;
        }
        Some(self.center_multiplier.mul_add(center, lower) + upper)
    }
}
