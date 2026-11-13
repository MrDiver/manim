//! The core's errors as Python exceptions: what the renderer and the
//! compositor report (error.rs) and what resolve/ cannot resolve.

use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::error::Error;
use crate::resolve::Unsupported;

impl From<Error> for PyErr {
    fn from(error: Error) -> PyErr {
        match error {
            Error::Gpu(message) | Error::Shader(message) => PyRuntimeError::new_err(message),
            Error::Unsupported(message) => PyNotImplementedError::new_err(message),
            Error::Invalid(message) => PyValueError::new_err(message),
        }
    }
}

impl From<Unsupported> for PyErr {
    fn from(error: Unsupported) -> PyErr {
        PyNotImplementedError::new_err(error.0)
    }
}
