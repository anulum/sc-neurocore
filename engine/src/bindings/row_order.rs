// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Row order of borrowed NumPy arrays

//! Borrow NumPy storage as a flat slice only when its rows lie one after the other.

use std::fmt;

use numpy::{ndarray::Dimension, AsSliceError, Element, PyReadonlyArray, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, PyErr};

/// Say why the elements of an array cannot be borrowed row by row.
#[derive(Debug)]
pub(crate) enum RowOrderError {
    /// The memory runs down the columns, as in Fortran order.
    Columns,
    /// The memory has gaps or is misaligned.
    Slice(AsSliceError),
}

impl fmt::Display for RowOrderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Columns => {
                write!(
                    formatter,
                    "The given array is stored by columns, not C-contiguous."
                )
            }
            Self::Slice(error) => error.fmt(formatter),
        }
    }
}

impl From<RowOrderError> for PyErr {
    fn from(error: RowOrderError) -> Self {
        match error {
            RowOrderError::Columns => PyValueError::new_err(error.to_string()),
            RowOrderError::Slice(error) => error.into(),
        }
    }
}

/// Return the elements of an array in C order.
///
/// `as_slice` alone also grants the slice of an array in Fortran order. That slice runs down
/// the columns, so a caller that divides it by the shape reads another matrix.
///
/// # Errors
///
/// Refuses an array in Fortran order, with gaps or that is misaligned.
pub(crate) fn row_major<'a, T: Element, D: Dimension>(
    array: &'a PyReadonlyArray<'_, T, D>,
) -> Result<&'a [T], RowOrderError> {
    let elements = array.as_slice().map_err(RowOrderError::Slice)?;
    if array.is_c_contiguous() {
        Ok(elements)
    } else {
        Err(RowOrderError::Columns)
    }
}
