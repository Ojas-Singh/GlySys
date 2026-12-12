//! The step policy of the L-BFGS line search: where each backtracking search starts, and how many calls one
//! minimisation may spend.
//!
//! The line search of [`crate::resumable::LbfgsState`] is Armijo backtracking (sufficient decrease only, halving the
//! step; no curvature test, no expansion). The historical behaviour, which [`StepPolicy::default`] reproduces bit for
//! bit, tries `LbfgsConfig::initial_step` as the first trial of EVERY iteration. For a quasi-Newton direction, whose
//! natural length is the unit step, that is `initial_step` times too short, and a minimisation capped at a few tens of
//! iterations stops far from the minimum. [`StepPolicy::engine`] is the combination measured in SugarGLIDER's docking
//! search (see the pull request that introduced it).
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StepPolicy {
    /// First trial step of an iteration that has curvature pairs (a quasi-Newton direction). `None`: `initial_step`.
    pub history_step: Option<f64>,
    /// Cap on the length of the first trial move of an iteration without curvature pairs (steepest descent):
    /// step = min(`initial_step`, cap / |g|). `None`: `initial_step`. When set, the line-search floor is relative to the
    /// first trial step (2^-30 of it) instead of the absolute 1e-12, which a long gradient would otherwise already be
    /// below at its first trial.
    pub first_length: Option<f64>,
    /// Stop a minimisation after this many objective calls per iteration of its iteration cap (rounded up).
    /// `None`: only the iteration cap applies.
    pub eval_ratio: Option<f64>,
}

impl Default for StepPolicy {
    fn default() -> Self {
        Self {
            history_step: None,
            first_length: None,
            eval_ratio: None,
        }
    }
}

impl StepPolicy {
    /// Unit step for quasi-Newton directions, a first move of at most 1 length unit, at most 1.35 calls per
    /// iteration of the cap (the call budget of the historical policy at a 30-iteration cap).
    pub fn engine() -> Self {
        Self {
            history_step: Some(1.0),
            first_length: Some(1.0),
            eval_ratio: Some(1.35),
        }
    }
    pub(crate) fn is_valid(&self) -> bool {
        let positive = |x: Option<f64>| x.is_none_or(|x| x.is_finite() && x > 0.);
        positive(self.history_step) && positive(self.first_length) && positive(self.eval_ratio)
    }
    /// First trial step of a search at an iteration with (`has_history`) or without curvature pairs; `g_norm` is the
    /// Euclidean norm of the gradient.
    pub(crate) fn first_trial_step(
        &self,
        initial_step: f64,
        has_history: bool,
        g_norm: f64,
    ) -> f64 {
        if has_history {
            return self.history_step.unwrap_or(initial_step);
        }
        match self.first_length {
            Some(cap) if g_norm > 0.0 => initial_step.min(cap / g_norm),
            _ => initial_step,
        }
    }
    pub(crate) fn floor_ratio(&self) -> f64 {
        // 2^-30
        9.313225746154785e-10
    }
    pub(crate) fn evaluation_cap(&self, max_iterations: usize) -> Option<usize> {
        self.eval_ratio
            .map(|r| (r * max_iterations as f64).ceil() as usize)
    }
}
