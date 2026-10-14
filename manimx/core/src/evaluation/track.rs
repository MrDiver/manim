//! One root signal's track: its base value and the entries of the
//! animations on it. Ports `SignalTrack` and `Placement.progress` from
//! manimx/animation/signals/signal_tracks.py.

use pyo3::prelude::*;

use crate::evaluation::callbacks::Callbacks;
use crate::evaluation::contribution::Contribution;
use crate::evaluation::rates::Rate;
use crate::evaluation::value::{Kind, Value};

/// A placement's appearance on one track (`Entry` with its `Placement`).
pub struct Entry {
    pub start: f64,
    pub duration: f64,
    pub rate: Rate,
    /// RELATIVE changes combine with the value so far; ABSOLUTE ones
    /// replace it.
    pub relative: bool,
    /// The signal's value when the animation starts (`Entry.start_value`).
    pub start_value: Value,
    pub contribution: Contribution,
}

impl Entry {
    /// `Placement.progress`: the rate-mapped progress at time `t`.
    fn progress(&self, py: Python<'_>, t: f64) -> PyResult<f64> {
        if self.duration <= 0.0 {
            return Ok(1.0); // instantaneous: done from its start time on
        }
        // At and after the end exactly 1 (`Placement.progress`): the
        // quotient can round to just below 1 and miss a switch at the end.
        let linear = if t >= self.start + self.duration {
            1.0
        } else {
            ((t - self.start) / self.duration).clamp(0.0, 1.0)
        };
        self.rate.at(py, linear)
    }
}

pub struct Track {
    /// Index of the signal in the evaluator's slots.
    pub slot: usize,
    pub base: Value,
    /// In authoring order.
    pub entries: Vec<Entry>,
}

impl Track {
    /// When the value can change: from the first entry's start to the last
    /// one's end. Before it the value is the base (no entry has started),
    /// from its end on every entry is done and holds its last value.
    pub fn span(&self) -> (f64, f64) {
        self.entries
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(start, end), entry| {
                (
                    start.min(entry.start),
                    end.max(entry.start + entry.duration.max(0.0)),
                )
            })
    }

    /// Whether the value can differ between times `a` and `b`, given its
    /// `span`: unless both lie before the span or both at or after its end.
    pub fn changes_between((start, end): (f64, f64), a: f64, b: f64) -> bool {
        !(a < start && b < start || a >= end && b >= end)
    }

    /// `SignalTrack.value_at(t)`: the entries that have started, folded in
    /// authoring order.
    pub fn value_at(
        &self,
        py: Python<'_>,
        kind: &Kind,
        t: f64,
        callbacks: &mut Callbacks,
    ) -> PyResult<Value> {
        let mut value = self.base.clone();
        for entry in &self.entries {
            if entry.start > t {
                continue;
            }
            let alpha = entry.progress(py, t)?;
            let contribution =
                entry
                    .contribution
                    .at(py, kind, alpha, &entry.start_value, callbacks)?;
            value = if entry.relative {
                kind.combine(py, &value, &contribution)?
            } else {
                kind.validate(py, contribution)?
            };
        }
        Ok(value)
    }
}
