use rayon::ThreadPool;

use super::missing::{float_with_missing, mask_inputs};
use super::parallel;

pub(super) struct Interplevel<'a> {
    field: &'a [f64],
    vertical: &'a [f64],
    plane: usize,
    levels: usize,
    order: VerticalOrder,
}

impl<'a> Interplevel<'a> {
    pub(super) fn new(field: &'a [f64], vertical: &'a [f64], plane: usize, levels: usize) -> Self {
        Self {
            field,
            vertical,
            plane,
            levels,
            order: VerticalOrder::from_endpoints(vertical[0], vertical[(levels - 1) * plane]),
        }
    }

    pub(super) fn at(&self, column: usize, target: f64, missing: f64) -> f64 {
        interpolate_column::<false>(
            self.levels,
            |k| self.field[k * self.plane + column],
            |k| self.vertical[k * self.plane + column],
            self.order,
            target,
            missing,
        )
    }

    /// Return one horizontal plane per target in Fortran index order.
    pub(super) fn interpolate_targets(
        &self,
        targets: &[f64],
        missing: f64,
        pool: Option<&ThreadPool>,
    ) -> Vec<f64> {
        let mut output = vec![0.0; self.plane * targets.len()];
        parallel::fill(&mut output, pool, |index| {
            self.at(index % self.plane, targets[index / self.plane], missing)
        });
        output
    }
}

/// Read all source levels for each column and return all targets for that column.
pub(super) fn interpolate_columns(
    fields: [Vec<f64>; 2],
    missing: [Vec<f64>; 2],
    source_levels: usize,
    targets: &[f64],
    descending: &[bool],
    pool: Option<&ThreadPool>,
) -> Vec<f64> {
    let [field, vertical] = mask_inputs(fields, missing);
    let mut output = vec![f64::NAN; descending.len() * targets.len()];
    parallel::fill(&mut output, pool, |index| {
        let column = index / targets.len();
        let offset = column * source_levels;
        interpolate_column::<false>(
            source_levels,
            |k| field[offset + k],
            |k| vertical[offset + k],
            VerticalOrder::from_descending(descending[column]),
            targets[index % targets.len()],
            f64::NAN,
        )
    });
    output
}

#[derive(Clone, Copy)]
pub(super) enum VerticalOrder {
    Ascending,
    Descending,
}

impl VerticalOrder {
    pub(super) fn from_endpoints(first: f64, last: f64) -> Self {
        Self::from_descending(first > last)
    }

    fn from_descending(descending: bool) -> Self {
        if descending {
            Self::Descending
        } else {
            Self::Ascending
        }
    }
}

pub(super) fn level_is_descending(first: f64, last: f64, missing: &[f64]) -> bool {
    let first = float_with_missing(first, missing);
    let last = float_with_missing(last, missing);
    matches!(
        VerticalOrder::from_endpoints(first, last),
        VerticalOrder::Descending
    )
}

pub(super) fn interpolate_column<const INCLUDE_LOWER: bool>(
    levels: usize,
    field: impl Fn(usize) -> f64,
    vertical: impl Fn(usize) -> f64,
    order: VerticalOrder,
    target: f64,
    missing: f64,
) -> f64 {
    for k in (1..levels).rev() {
        let (lower, upper) = match order {
            VerticalOrder::Ascending => (k - 1, k),
            VerticalOrder::Descending => (k, k - 1),
        };
        let lower_z = vertical(lower);
        let upper_z = vertical(upper);
        if (lower_z < target || (INCLUDE_LOWER && lower_z == target)) && target < upper_z {
            let upper_weight = (target - lower_z) / (upper_z - lower_z);
            let lower_weight = 1.0 - upper_weight;
            return lower_weight.mul_add(field(lower), upper_weight * field(upper));
        }
    }
    missing
}
