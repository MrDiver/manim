//! `manimx._core.Quaternion`: a rotation as a quaternion `(w, x, y, z)`,
//! the value of a node's `rotation` signal and of a `Transform`'s
//! rotation (`manimx.robjects.Quaternion`). It is a `glam::DQuat`, the
//! type evaluation computes rotations with, so a rotation crosses
//! between Python and the core without a conversion.
//!
//! Quaternions and rotations: K. Shoemake, "Animating rotation with
//! quaternion curves", SIGGRAPH 1985, https://doi.org/10.1145/325165.325242.

use glam::{DMat3, DQuat, DVec3};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

#[pyclass(module = "manimx._core", frozen, skip_from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub struct Quaternion {
    pub value: DQuat,
}

/// The quaternion a Python object is; a TypeError names what it was.
pub fn quaternion_from_py(object: &Bound<'_, PyAny>) -> PyResult<DQuat> {
    match object.cast::<Quaternion>() {
        Ok(quaternion) => Ok(quaternion.get().value),
        Err(_) => Err(PyTypeError::new_err(format!(
            "rotation must be a Quaternion, got {}",
            object.get_type().name()?
        ))),
    }
}

/// `value` as a Python `Quaternion`.
pub fn quaternion_to_py(py: Python<'_>, value: DQuat) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, Quaternion { value })?.into_any())
}

/// The shortest arc from `start` to `end` at `alpha` (slerp; `q` and
/// `-q` are the same rotation, so `end` is taken on `start`'s side).
pub fn slerp(start: DQuat, end: DQuat, alpha: f64) -> DQuat {
    let end = if start.dot(end) < 0.0 { -end } else { end };
    start.slerp(end, alpha)
}

#[pymethods]
impl Quaternion {
    #[new]
    fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Quaternion {
            value: DQuat::from_xyzw(x, y, z, w),
        }
    }

    /// No rotation: `Quaternion(1, 0, 0, 0)`.
    #[classattr]
    fn one() -> Self {
        Quaternion {
            value: DQuat::IDENTITY,
        }
    }

    /// The rotation of `|vector|` radians around `vector`.
    #[staticmethod]
    fn from_rotation_vector(vector: [f64; 3]) -> Self {
        Quaternion {
            value: DQuat::from_scaled_axis(DVec3::from(vector)),
        }
    }

    #[getter]
    fn w(&self) -> f64 {
        self.value.w
    }

    #[getter]
    fn x(&self) -> f64 {
        self.value.x
    }

    #[getter]
    fn y(&self) -> f64 {
        self.value.y
    }

    #[getter]
    fn z(&self) -> f64 {
        self.value.z
    }

    /// `(w, x, y, z)`.
    #[getter]
    fn components(&self) -> (f64, f64, f64, f64) {
        let q = self.value;
        (q.w, q.x, q.y, q.z)
    }

    /// The same rotation with length 1; a zero quaternion is no rotation
    /// and a ValueError.
    fn normalized(&self) -> PyResult<Self> {
        if self.value.length_squared() == 0.0 {
            return Err(PyValueError::new_err(
                "rotation quaternion must not be zero",
            ));
        }
        Ok(Quaternion {
            value: self.value.normalize(),
        })
    }

    /// The 3x3 rotation matrix (of the normalized quaternion).
    fn rotation_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let matrix = DMat3::from_quat(self.normalized()?.value);
        // numpy rows: glam stores columns, so the transpose's columns.
        let rows = matrix.transpose().to_cols_array().to_vec();
        rows.into_pyarray(py).reshape(vec![3, 3])
    }

    /// The rotation as a vector: its axis, as long as its angle in radians.
    fn rotation_vector(&self) -> PyResult<(f64, f64, f64)> {
        let q = self.normalized()?.value;
        let axis = DVec3::new(q.x, q.y, q.z);
        let length = axis.length();
        if length == 0.0 {
            return Ok((0.0, 0.0, 0.0));
        }
        let turned = axis * (2.0 * length.atan2(q.w) / length);
        Ok((turned.x, turned.y, turned.z))
    }

    /// `vectors` (three numbers, or rows of three) rotated, in the same shape.
    fn rotate<'py>(
        &self,
        py: Python<'py>,
        vectors: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let numpy = py.import("numpy")?;
        let converted = numpy.call_method1("ascontiguousarray", (vectors, "float64"))?;
        let array = converted.cast::<PyArrayDyn<f64>>()?;
        let shape = array.shape().to_vec();
        if shape.last() != Some(&3) {
            return Err(PyValueError::new_err(format!(
                "vectors must have three components each, got shape {shape:?}"
            )));
        }
        let rotation = self.normalized()?.value;
        let mut data = array.to_vec()?;
        for vector in data.chunks_exact_mut(3) {
            let turned = rotation * DVec3::new(vector[0], vector[1], vector[2]);
            vector.copy_from_slice(&turned.to_array());
        }
        data.into_pyarray(py).reshape(shape)
    }

    /// The rotation `alpha` of the shortest arc from this one to `end`.
    fn slerp(&self, end: &Quaternion, alpha: f64) -> Self {
        Quaternion {
            value: slerp(self.value, end.value, alpha),
        }
    }

    /// `a * b`: the rotation `b`, then `a`. `a * 2.0`: each component doubled.
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(quaternion) = other.cast::<Quaternion>() {
            return Ok(Quaternion {
                value: self.value * quaternion.get().value,
            });
        }
        Ok(Quaternion {
            value: self.value * other.extract::<f64>()?,
        })
    }

    fn __rmul__(&self, factor: f64) -> Self {
        Quaternion {
            value: self.value * factor,
        }
    }

    fn __truediv__(&self, divisor: f64) -> Self {
        Quaternion {
            value: self.value / divisor,
        }
    }

    fn __neg__(&self) -> Self {
        Quaternion { value: -self.value }
    }

    /// The length: 1 for a rotation.
    fn __abs__(&self) -> f64 {
        self.value.length()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Quaternion>()
            .is_ok_and(|quaternion| quaternion.get().value == self.value)
    }

    fn __hash__(&self) -> u64 {
        let q = self.value;
        [q.w, q.x, q.y, q.z]
            .iter()
            .fold(17u64, |hash, part| hash.wrapping_mul(31) ^ part.to_bits())
    }

    fn __repr__(&self) -> String {
        let q = self.value;
        format!("Quaternion({}, {}, {}, {})", q.w, q.x, q.y, q.z)
    }

    /// For copying and pickling: the arguments that make this quaternion.
    fn __getnewargs__(&self) -> (f64, f64, f64, f64) {
        self.components()
    }
}
