use super::interplevel::{VerticalOrder, interpolate_column};

pub(super) struct HorizontalSample {
    corners: [usize; 4],
    weights: [f64; 4],
}

impl HorizontalSample {
    pub(super) fn new(nx: usize, ny: usize, x: f64, y: f64) -> Self {
        let (i, wx) = cell(nx, x);
        let (j, wy) = cell(ny, y);
        let lower_left = j * nx + i;
        Self {
            corners: [
                lower_left,
                lower_left + 1,
                lower_left + nx,
                lower_left + nx + 1,
            ],
            weights: [
                wx * wy,
                (1.0 - wx) * wy,
                wx * (1.0 - wy),
                (1.0 - wx) * (1.0 - wy),
            ],
        }
    }

    pub(super) fn at(&self, plane: &[f64]) -> f64 {
        let [a, b, c, d] = self.corners.map(|index| plane[index]);
        let [wa, wb, wc, wd] = self.weights;
        let lower = wa.mul_add(a, wb * b);
        let with_upper_left = wc.mul_add(c, lower);
        wd.mul_add(d, with_upper_left)
    }
}

fn cell(grid_size: usize, coordinate: f64) -> (usize, f64) {
    let fortran_coordinate = coordinate + 1.0;
    let index = (fortran_coordinate as i32).clamp(1, grid_size as i32 - 1);
    (
        (index - 1) as usize,
        f64::from(index + 1) - fortran_coordinate,
    )
}

pub(super) struct VerticalProfile<'a> {
    field: &'a [f64],
    vertical: &'a [f64],
    order: VerticalOrder,
}

impl<'a> VerticalProfile<'a> {
    pub(super) fn new(field: &'a [f64], vertical: &'a [f64]) -> Self {
        Self {
            field,
            vertical,
            order: VerticalOrder::from_endpoints(vertical[0], vertical[vertical.len() - 1]),
        }
    }

    pub(super) fn at(&self, target: f64, missing: f64) -> f64 {
        interpolate_column::<true>(
            self.field.len(),
            |k| self.field[k],
            |k| self.vertical[k],
            self.order,
            target,
            missing,
        )
    }
}
