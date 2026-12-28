pub(super) fn mask_inputs<const N: usize>(
    mut fields: [Vec<f64>; N],
    missing: [Vec<f64>; N],
) -> [Vec<f64>; N] {
    for (field, sentinels) in fields.iter_mut().zip(missing) {
        mask_field(field, &sentinels);
    }
    fields
}

pub(super) fn mask_field(field: &mut [f64], sentinels: &[f64]) {
    if !sentinels.is_empty() {
        for value in field {
            *value = float_with_missing(*value, sentinels);
        }
    }
}

pub(super) fn float_with_missing(value: f64, missing: &[f64]) -> f64 {
    if missing.contains(&value) {
        f64::NAN
    } else {
        value
    }
}

pub(super) fn integer_with_missing(
    value: u64,
    signed: bool,
    integer_missing: &[u64],
    float_missing: &[f64],
) -> f64 {
    let numeric = if signed {
        value as i64 as f64
    } else {
        value as f64
    };
    if integer_missing.contains(&value) || float_missing.contains(&numeric) {
        f64::NAN
    } else {
        numeric
    }
}

pub(super) struct IntegerDtype {
    pub bits: u8,
    pub signed: bool,
}

impl IntegerDtype {
    pub(super) fn classify(
        &self,
        sentinels: impl IntoIterator<Item = (i128, u8, bool)>,
        mut floating: Vec<f64>,
    ) -> (Vec<u64>, Vec<f64>) {
        let value_bits = self.bits - u8::from(self.signed);
        let max = (1_i128 << value_bits) - 1;
        let min = if self.signed { -max - 1 } else { 0 };
        let mut integer = Vec::new();
        for (value, bits, signed) in sentinels {
            // Mixing uint64 with any signed integer promotes the comparison to float64.
            if signed != self.signed
                && ((!self.signed && self.bits == 64) || (!signed && bits == 64))
            {
                floating.push(value as f64);
            } else if (min..=max).contains(&value) {
                integer.push(value as u64);
            }
        }
        (integer, floating)
    }
}
