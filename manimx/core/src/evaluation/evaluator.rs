//! The evaluator: every signal of a prepared scene in one table, set to
//! its value at any time. The Rust side of `ScenePlan`
//! (manimx/animation/plan.py), and the counterpart of
//! `PreparedScene.evaluate()`:
//!
//! 1. the two time signals are set (`scene_time`, `global_time`);
//! 2. every track whose value can have changed since the last evaluated
//!    time folds its entries at the compiled time;
//! 3. every derived signal whose inputs changed is computed again, in
//!    dependency order (each changed slot queues the derived signals that
//!    read it, so the others are not looked at).
//!
//! Each slot keeps a version that increases exactly when its value
//! changes, like `Signal.version`, so later stages can skip what did not
//! change.
//!
//! The values and versions are shared lists: a `FrameState` (what one
//! frame shows) holds the lists themselves, not a copy, and the evaluator
//! copies a list only when it changes a value while a kept state still
//! holds it (motion blur keeps every sub-frame's). So taking a frame's
//! state costs nothing, however many signals the scene has.
//!
//! A scene that grows while it runs (a fragment, `SceneRunner`) is
//! appended to, not built again: `add_signals` adds slots, `add_entries`
//! and `replace_track` change single tracks, and each changed track is
//! marked stale so the next evaluation folds it whatever the time; the
//! other tracks keep their values. A fragment then costs what it touches,
//! not what the scene holds.

use pyo3::exceptions::PyValueError;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::evaluation::callbacks::Callbacks;
use crate::evaluation::contribution::{Contribution, Keyframes, Window};
use crate::evaluation::paths;
use crate::evaluation::rates::Rate;
use crate::evaluation::track::{Entry, Track};
use crate::evaluation::value::{Kind, Value};
use crate::robjects::new_uid;

/// How a derived signal computes its value from its inputs.
enum Derivation {
    /// `input + offset` (`PositionMixin.follow()`).
    Offset(f64),
    /// `partial_path(points, start, end)`: the drawn part of a path
    /// (`DrawnPart`, the `drawn_points` of Shape2D and Curve3D).
    DrawnPart,
    /// A Python function of the input values (`derive()`).
    Python(Py<PyAny>),
}

struct Derived {
    slot: usize,
    inputs: Vec<usize>,
    derivation: Derivation,
    /// The input versions it was last computed from (empty: never).
    seen: Vec<u64>,
}

#[pyclass(module = "manimx._core")]
pub struct Evaluator {
    kinds: Arc<Vec<Kind>>,
    /// Each signal's current value, version, and its value as a Python
    /// object (made on first request after a change).
    values: Arc<Vec<Value>>,
    versions: Arc<Vec<u64>>,
    values_py: Vec<Option<Py<PyAny>>>,
    /// Names this evaluator in the states it hands out (`FrameState::origin`).
    id: u64,
    /// States handed out so far.
    states: u64,
    /// The slots whose values changed since the last state was handed out
    /// (None: too many to list, after many evaluations without a state).
    changed: Option<Vec<usize>>,
    tracks: Vec<Track>,
    /// Each track's `Track::span`, in one list: checking which tracks may
    /// have changed reads only this.
    spans: Vec<(f64, f64)>,
    /// Per track: changed since the last evaluation, so folded next time
    /// even if its span says its value cannot have changed.
    stale: Vec<bool>,
    /// The track of each animated slot (by index into `tracks`).
    track_of: HashMap<usize, usize>,
    /// The compiled time evaluated last (None: never).
    last_time: Option<f64>,
    /// The animations called back in Python.
    callbacks: Callbacks,
    /// In dependency order: inputs before the signals computed from them.
    derived: Vec<Derived>,
    /// The derived signals reading each slot (by index into `derived`).
    readers: HashMap<usize, Vec<usize>>,
    /// Derived signals with an input changed since they were computed,
    /// in dependency order (a derived signal's readers come after it).
    pending: BTreeSet<usize>,
    scene_time: usize,
    global_time: usize,
}

#[pymethods]
impl Evaluator {
    /// `kinds[i]` is `(code, kind)`: the kind's name for the kinds the core
    /// knows, and the `SignalKind` object; `values[i]` is the signal's
    /// current value.
    #[new]
    fn new(
        kinds: Vec<(String, Py<PyAny>)>,
        values: Vec<Bound<'_, PyAny>>,
        scene_time: usize,
        global_time: usize,
    ) -> PyResult<Self> {
        if kinds.len() != values.len() {
            return Err(PyValueError::new_err("one kind per value"));
        }
        let kinds: Vec<Kind> = kinds
            .into_iter()
            .map(|(code, kind)| Kind::from_code(&code, kind))
            .collect();
        let values = kinds
            .iter()
            .zip(values)
            .map(|(kind, value)| kind.value_from_py(&value))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Evaluator {
            versions: Arc::new(vec![1; values.len()]),
            values_py: (0..values.len()).map(|_| None).collect(),
            values: Arc::new(values),
            kinds: Arc::new(kinds),
            id: new_uid(),
            states: 0,
            changed: None,
            tracks: Vec::new(),
            spans: Vec::new(),
            stale: Vec::new(),
            track_of: HashMap::new(),
            last_time: None,
            callbacks: Callbacks::default(),
            derived: Vec::new(),
            readers: HashMap::new(),
            pending: BTreeSet::new(),
            scene_time,
            global_time,
        })
    }

    /// Add an animation that is called back (`Animation.contributions`)
    /// with the start value of each of its targets; returns the index its
    /// track entries name (`("python", index, target)`).
    fn add_callback(&mut self, animation: Py<PyAny>, start_values: Bound<'_, PyTuple>) -> usize {
        self.callbacks.add(animation, start_values.unbind())
    }

    /// Add the track of signal `slot`. Each entry is `(start, duration,
    /// rate, relative, start_value, contribution)` with `rate` and
    /// `contribution` tagged tuples (see manimx/animation/plan.py).
    fn add_track(
        &mut self,
        slot: usize,
        base: Bound<'_, PyAny>,
        entries: Vec<Bound<'_, PyTuple>>,
    ) -> PyResult<()> {
        if self.track_of.contains_key(&slot) {
            return Err(PyValueError::new_err(format!("slot {slot} has a track")));
        }
        self.replace_track(slot, base, entries)
    }

    /// Append `entries` (as for `add_track`) after the entries of the
    /// track of `slot`, adding the track with `base` if it has none.
    fn add_entries(
        &mut self,
        slot: usize,
        base: Bound<'_, PyAny>,
        entries: Vec<Bound<'_, PyTuple>>,
    ) -> PyResult<()> {
        let entries = self.parse_entries(slot, entries)?;
        if let Some(&index) = self.track_of.get(&slot) {
            self.tracks[index].entries.extend(entries);
            self.mark_stale(index);
        } else {
            let base = self.kinds[slot].value_from_py(&base)?;
            self.put_track(slot, base, entries);
        }
        Ok(())
    }

    /// Set the track of `slot` to `base` and `entries` (as for
    /// `add_track`), dropping its old entries: what an entry inserted
    /// before later ones, or a moved placement, needs.
    fn replace_track(
        &mut self,
        slot: usize,
        base: Bound<'_, PyAny>,
        entries: Vec<Bound<'_, PyTuple>>,
    ) -> PyResult<()> {
        let entries = self.parse_entries(slot, entries)?;
        let base = self.kinds[slot].value_from_py(&base)?;
        self.put_track(slot, base, entries);
        Ok(())
    }

    /// Add one slot per `(kind, value)` (as for the constructor); returns
    /// the first new slot. New slots count as changed in the next state.
    fn add_signals(
        &mut self,
        py: Python<'_>,
        kinds: Vec<(String, Py<PyAny>)>,
        values: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        if kinds.len() != values.len() {
            return Err(PyValueError::new_err("one kind per value"));
        }
        let first = self.values.len();
        if Arc::get_mut(&mut self.kinds).is_none() {
            // A kept FrameState holds the list: it keeps that one.
            self.kinds = Arc::new(self.kinds.iter().map(|kind| kind.clone_ref(py)).collect());
        }
        for ((code, kind), value) in kinds.into_iter().zip(values) {
            let kind = Kind::from_code(&code, kind);
            let value = kind.value_from_py(&value)?;
            Arc::get_mut(&mut self.kinds).unwrap().push(kind);
            Arc::make_mut(&mut self.values).push(value);
            Arc::make_mut(&mut self.versions).push(1);
            self.values_py.push(None);
            let slot = self.values.len() - 1;
            if let Some(changed) = &mut self.changed {
                changed.push(slot);
            }
        }
        Ok(first)
    }

    /// Give callback `index` new start values (an entry before it on one
    /// of its targets' tracks was inserted or moved).
    fn set_callback_start_values(&mut self, index: usize, start_values: Bound<'_, PyTuple>) {
        self.callbacks.set_start_values(index, start_values.unbind());
    }

    /// Add derived signal `slot`, computed from `inputs` by `derivation`:
    /// `("offset", d)`, `("drawn_part",)` or `("python", function)`. Add them in dependency order.
    fn add_derived(
        &mut self,
        slot: usize,
        inputs: Vec<usize>,
        derivation: Bound<'_, PyTuple>,
    ) -> PyResult<()> {
        let tag: String = derivation.get_item(0)?.extract()?;
        let derivation = match tag.as_str() {
            "offset" => Derivation::Offset(derivation.get_item(1)?.extract()?),
            "drawn_part" => Derivation::DrawnPart,
            "python" => Derivation::Python(derivation.get_item(1)?.unbind()),
            _ => return Err(PyValueError::new_err(format!("unknown derivation {tag:?}"))),
        };
        let index = self.derived.len();
        for &input in &inputs {
            self.readers.entry(input).or_default().push(index);
        }
        self.pending.insert(index); // never computed
        self.derived.push(Derived {
            slot,
            inputs,
            derivation,
            seen: Vec::new(),
        });
        Ok(())
    }

    /// Set every signal to its value at compiled time `t`. Only tracks
    /// whose value can differ between the last evaluated time and `t`
    /// are folded (`Track::changes_between`), and only derived signals
    /// with an input that changed are computed; the others keep theirs, so
    /// a frame costs what is animated around it, not what the scene holds.
    fn evaluate(
        &mut self,
        py: Python<'_>,
        t: f64,
        scene_time: f64,
        global_time: f64,
    ) -> PyResult<()> {
        self.set(py, self.scene_time, Value::Scalar(scene_time))?;
        self.set(py, self.global_time, Value::Scalar(global_time))?;
        self.callbacks.clear();
        let last = self.last_time.replace(t);
        for index in 0..self.tracks.len() {
            let stale = std::mem::take(&mut self.stale[index]);
            if !stale
                && last.is_some_and(|last| !Track::changes_between(self.spans[index], last, t))
            {
                continue;
            }
            let track = &self.tracks[index];
            let slot = track.slot;
            let value = track.value_at(py, &self.kinds[slot], t, &mut self.callbacks)?;
            let value = self.kinds[slot].validate(py, value)?;
            self.set(py, slot, value)?;
        }
        // In dependency order: computing one may queue its readers, later.
        while let Some(index) = self.pending.pop_first() {
            self.update_derived(py, index)?;
        }
        Ok(())
    }

    /// The values of every slot right now, kept while the evaluator moves
    /// on to other times (motion blur evaluates every sub-frame first).
    /// Shares the evaluator's lists (see the module docs).
    /// It says which slots changed since the state before it
    /// (`FrameState::changed`), so a scene graph can rebuild only those.
    fn state(&mut self) -> FrameState {
        self.states += 1;
        FrameState {
            kinds: self.kinds.clone(),
            values: self.values.clone(),
            versions: self.versions.clone(),
            origin: Some((self.id, self.states)),
            changed: self.changed.replace(Vec::new()).map(Arc::new),
        }
    }

    /// The value of signal `slot`, as the Python signal holds it.
    fn value(&mut self, py: Python<'_>, slot: usize) -> PyResult<Py<PyAny>> {
        if self.values_py[slot].is_none() {
            self.values_py[slot] = Some(self.kinds[slot].value_to_py(py, &self.values[slot])?);
        }
        Ok(self.values_py[slot].as_ref().unwrap().clone_ref(py))
    }

    /// Increases exactly when the value of signal `slot` changes.
    fn version(&self, slot: usize) -> u64 {
        self.versions[slot]
    }

    #[getter]
    fn slot_count(&self) -> usize {
        self.values.len()
    }
}

impl Evaluator {
    /// The entries of the track of `slot`, from their tuples (see `add_track`).
    fn parse_entries(&self, slot: usize, entries: Vec<Bound<'_, PyTuple>>) -> PyResult<Vec<Entry>> {
        let kind = &self.kinds[slot];
        let mut parsed = Vec::with_capacity(entries.len());
        for entry in entries {
            parsed.push(Entry {
                start: entry.get_item(0)?.extract()?,
                duration: entry.get_item(1)?.extract()?,
                rate: parse_rate(&entry.get_item(2)?.cast_into::<PyTuple>()?)?,
                relative: entry.get_item(3)?.extract()?,
                start_value: kind.value_from_py(&entry.get_item(4)?)?,
                contribution: parse_contribution(
                    kind,
                    &entry.get_item(5)?.cast_into::<PyTuple>()?,
                )?,
            });
        }
        Ok(parsed)
    }

    /// Make a track of `slot` from `base` and `entries`, in place of its
    /// old one (dropped, not kept beside it).
    fn put_track(&mut self, slot: usize, base: Value, entries: Vec<Entry>) {
        let track = Track {
            slot,
            base,
            entries,
        };
        if let Some(&index) = self.track_of.get(&slot) {
            self.tracks[index] = track;
            self.mark_stale(index);
        } else {
            self.track_of.insert(slot, self.tracks.len());
            self.spans.push(track.span());
            self.stale.push(true);
            self.tracks.push(track);
        }
    }

    /// Track `index` changed: fold it on the next evaluation.
    fn mark_stale(&mut self, index: usize) {
        self.spans[index] = self.tracks[index].span();
        self.stale[index] = true;
    }

    /// Store `value` in `slot` unless it equals the current one.
    fn set(&mut self, py: Python<'_>, slot: usize, value: Value) -> PyResult<()> {
        if self.kinds[slot].equal(py, &self.values[slot], &value)? {
            return Ok(());
        }
        // Copies the list only while a kept FrameState holds it.
        Arc::make_mut(&mut self.values)[slot] = value;
        Arc::make_mut(&mut self.versions)[slot] += 1;
        self.values_py[slot] = None;
        if let Some(readers) = self.readers.get(&slot) {
            self.pending.extend(readers);
        }
        if let Some(changed) = &mut self.changed {
            if changed.len() < self.values.len() {
                changed.push(slot);
            } else {
                self.changed = None; // as good as everything
            }
        }
        Ok(())
    }

    /// Compute derived signal `index` again if any of its inputs changed.
    fn update_derived(&mut self, py: Python<'_>, index: usize) -> PyResult<()> {
        let derived = &self.derived[index];
        if derived.seen.len() == derived.inputs.len()
            && derived
                .inputs
                .iter()
                .zip(&derived.seen)
                .all(|(&input, &version)| self.versions[input] == version)
        {
            return Ok(()); // no input changed (checked without allocating: most never change)
        }
        let inputs = derived.inputs.clone();
        let versions: Vec<u64> = inputs.iter().map(|&input| self.versions[input]).collect();
        let slot = self.derived[index].slot;
        let value = match &self.derived[index].derivation {
            Derivation::Offset(offset) => Value::Scalar(self.values[inputs[0]].scalar()? + offset),
            Derivation::DrawnPart => {
                let start = self.values[inputs[1]].scalar()?;
                let end = self.values[inputs[2]].scalar()?;
                match &self.values[inputs[0]] {
                    // Fully drawn (nearly always): the same array, not a copy.
                    Value::Array(points) if start <= 0.0 && end >= 1.0 => {
                        Value::Array(points.clone())
                    }
                    Value::Array(points) => {
                        Value::Array(Arc::new(paths::partial_path(points, start, end)))
                    }
                    _ => return Err(PyValueError::new_err("drawn_points needs a path")),
                }
            }
            Derivation::Python(function) => {
                let function = function.clone_ref(py);
                let arguments = inputs
                    .iter()
                    .map(|&input| self.value(py, input))
                    .collect::<PyResult<Vec<_>>>()?;
                let result = function.bind(py).call1(PyTuple::new(py, arguments)?)?;
                self.kinds[slot].value_from_py(&result)?
            }
        };
        let value = self.kinds[slot].validate(py, value)?;
        self.set(py, slot, value)?;
        self.derived[index].seen = versions;
        Ok(())
    }
}

fn parse_rate(rate: &Bound<'_, PyTuple>) -> PyResult<Rate> {
    let tag: String = rate.get_item(0)?.extract()?;
    Ok(match tag.as_str() {
        "linear" => Rate::Linear,
        "smooth" => Rate::Smooth {
            inflection: rate.get_item(1)?.extract()?,
        },
        "python" => Rate::Python(rate.get_item(1)?.unbind()),
        _ => return Err(PyValueError::new_err(format!("unknown rate {tag:?}"))),
    })
}

fn parse_contribution(kind: &Kind, contribution: &Bound<'_, PyTuple>) -> PyResult<Contribution> {
    let tag: String = contribution.get_item(0)?.extract()?;
    let item = |index: usize| contribution.get_item(index);
    Ok(match tag.as_str() {
        "to" => Contribution::To(kind.value_from_py(&item(1)?)?),
        "by" => Contribution::By(kind.value_from_py(&item(1)?)?),
        "ramp" => Contribution::Ramp {
            factor: item(1)?.extract()?,
            remaining: item(2)?.extract()?,
        },
        "power" => Contribution::Power {
            base: item(1)?.extract()?,
        },
        "turn" => Contribution::Turn {
            axis: item(1)?.extract()?,
            angle: item(2)?.extract()?,
        },
        "keyframes" => {
            let values: Vec<Bound<'_, PyAny>> = item(3)?.extract()?;
            // A value recorded again unchanged is the same object: keep
            // that, so unchanged stretches are recognized without comparing.
            let mut parsed: Vec<Value> = Vec::with_capacity(values.len());
            for (index, value) in values.iter().enumerate() {
                if index > 0 && value.is(&values[index - 1]) {
                    parsed.push(parsed[index - 1].clone());
                } else {
                    parsed.push(kind.value_from_py(value)?);
                }
            }
            Contribution::Keyframes(Keyframes {
                run_time: item(1)?.extract()?,
                times: item(2)?.extract()?,
                values: parsed,
            })
        }
        "between" => Contribution::Between {
            start: kind.value_from_py(&item(1)?)?,
            end: kind.value_from_py(&item(2)?)?,
            window: Window {
                lower: item(3)?.extract()?,
                upper: item(4)?.extract()?,
            },
        },
        "partial" => Contribution::Partial {
            points: kind.value_from_py(&item(1)?)?,
            window: Window {
                lower: item(2)?.extract()?,
                upper: item(3)?.extract()?,
            },
            reverse: item(4)?.extract()?,
        },
        "python" => Contribution::Python {
            callback: item(1)?.extract()?,
            target: item(2)?.extract()?,
        },
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown contribution {tag:?}"
            )))
        }
    })
}

/// The values and versions of all slots at one time: what a frame shows.
/// Cheap to keep: values are shared with the evaluator, not copied.
#[pyclass(module = "manimx._core", frozen)]
pub struct FrameState {
    pub kinds: Arc<Vec<Kind>>,
    pub values: Arc<Vec<Value>>,
    pub versions: Arc<Vec<u64>>,
    /// The evaluator that handed it out and how many states it had handed
    /// out then (None: made from values directly).
    pub origin: Option<(u64, u64)>,
    /// The slots changed since the evaluator's state before this one
    /// (None: unknown, as good as all).
    pub changed: Option<Arc<Vec<usize>>>,
}

#[pymethods]
impl FrameState {
    /// The given values as one frame's: `kinds` as for `Evaluator`.
    /// `Node.snapshot()` builds the render object of a node's current
    /// values from one (every version 1). A live game's frame
    /// (`LiveGame.frame`) passes the signals' own `versions` too, so a
    /// scene graph that is given one such state per tick rebuilds exactly
    /// the nodes whose signals changed since the last.
    #[new]
    #[pyo3(signature = (kinds, values, versions=None))]
    fn new(
        kinds: Vec<(String, Py<PyAny>)>,
        values: Vec<Bound<'_, PyAny>>,
        versions: Option<Vec<u64>>,
    ) -> PyResult<Self> {
        if kinds.len() != values.len() {
            return Err(PyValueError::new_err("one kind per value"));
        }
        if versions.as_ref().is_some_and(|v| v.len() != values.len()) {
            return Err(PyValueError::new_err("one version per value"));
        }
        let kinds: Vec<Kind> = kinds
            .into_iter()
            .map(|(code, kind)| Kind::from_code(&code, kind))
            .collect();
        let values = kinds
            .iter()
            .zip(&values)
            .map(|(kind, value)| kind.value_from_py(value))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(FrameState {
            versions: Arc::new(versions.unwrap_or_else(|| vec![1; values.len()])),
            kinds: Arc::new(kinds),
            values: Arc::new(values),
            origin: None,
            changed: None,
        })
    }

    /// The value of `slot`, as the Python signal holds it.
    fn value(&self, py: Python<'_>, slot: usize) -> PyResult<Py<PyAny>> {
        self.kinds[slot].value_to_py(py, &self.values[slot])
    }
}
