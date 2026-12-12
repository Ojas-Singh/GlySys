//! Resumable L-BFGS. A driver can batch independent requests without sharing
//! candidate histories or accepting dependent line-search trials together.
use super::*;

#[derive(Clone)]
enum Phase {
    Initial,
    Trial {
        direction: Vec<f64>,
        slope: f64,
        step: f64,
        candidate: Vec<f64>,
    },
    Done {
        converged: bool,
    },
}
/// Clone this state at a committed evaluation boundary to retain a CPU fallback
/// checkpoint. It contains no GPU objects, callbacks, or borrowed coordinates.
#[derive(Clone)]
pub struct LbfgsState {
    config: LbfgsConfig,
    started: Instant,
    phase: Phase,
    point: Vec<f64>,
    gradient: Vec<f64>,
    value: f64,
    iteration: usize,
    values: Vec<f64>,
    s: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    rho: Vec<f64>,
    /// Objective evaluations submitted so far (the initial point, accepted and rejected trials).
    evals: usize,
    /// Evaluation cap of this minimisation (`StepPolicy::eval_ratio` x the iteration cap).
    eval_cap: Option<usize>,
    /// A line search that has halved its step below this gives up.
    step_floor: f64,
}

/// The library's historical floor of the line search.
const STEP_FLOOR: f64 = 1e-12;

impl LbfgsState {
    pub fn new(initial: &[f64], config: &LbfgsConfig) -> Result<Self> {
        if config.max_iterations == 0
            || config.history_size == 0
            || !config.gradient_tolerance.is_finite()
            || config.gradient_tolerance <= 0.
            || !config.initial_step.is_finite()
            || config.initial_step <= 0.
            || !config.armijo.is_finite()
            || !(0.0..1.0).contains(&config.armijo)
            || config
                .time_limit_seconds
                .is_some_and(|x| !x.is_finite() || x <= 0.)
            || config
                .max_coordinate_step
                .is_some_and(|x| !x.is_finite() || x <= 0.)
            || !config.step_policy.is_valid()
        {
            return Err(OptimizationError::InvalidConfiguration(
                "positive iteration, history, tolerance, step and valid Armijo values are required"
                    .into(),
            ));
        }
        if initial.iter().any(|x| !x.is_finite()) {
            return Err(OptimizationError::NonFiniteObjective);
        }
        Ok(Self {
            config: config.clone(),
            started: Instant::now(),
            phase: Phase::Initial,
            point: initial.to_vec(),
            gradient: vec![0.; initial.len()],
            value: f64::NAN,
            iteration: 0,
            values: Vec::new(),
            s: Vec::new(),
            y: Vec::new(),
            rho: Vec::new(),
            evals: 0,
            eval_cap: config.step_policy.evaluation_cap(config.max_iterations),
            step_floor: STEP_FLOOR,
        })
    }
    /// Objective evaluations submitted so far.
    pub fn evaluations(&self) -> usize {
        self.evals
    }
    fn expired(&self) -> bool {
        self.config
            .time_limit_seconds
            .is_some_and(|t| self.started.elapsed().as_secs_f64() >= t)
    }
    /// At most one outstanding evaluation per candidate. Repeated calls return
    /// the same request, allowing a failed GPU dispatch to be retried on CPU.
    pub fn request(&mut self) -> Option<&[f64]> {
        if !matches!(self.phase, Phase::Initial | Phase::Done { .. }) && self.expired() {
            self.phase = Phase::Done { converged: false };
        }
        match &self.phase {
            Phase::Initial => Some(&self.point),
            Phase::Trial { candidate, .. } => Some(candidate),
            Phase::Done { .. } => None,
        }
    }
    /// Commit a completed evaluation. Returns progress only for an initial or
    /// accepted point. Rejected Armijo trials keep the committed point intact.
    pub fn submit(&mut self, value: f64, gradient: Vec<f64>) -> Result<Option<LbfgsProgress>> {
        if gradient.len() != self.point.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: self.point.len(),
                received: gradient.len(),
            });
        }
        if matches!(self.phase, Phase::Done { .. }) {
            return Err(OptimizationError::InvalidConfiguration(
                "completed optimizer has no pending evaluation".into(),
            ));
        }
        self.evals += 1;
        match &mut self.phase {
            Phase::Initial => {
                if !value.is_finite() || gradient.iter().any(|x| !x.is_finite()) {
                    return Err(OptimizationError::NonFiniteObjective);
                }
                self.value = value;
                self.gradient = gradient;
                self.values.push(value);
            }
            Phase::Trial {
                direction,
                slope,
                step,
                candidate,
            } => {
                if !value.is_finite()
                    || gradient.iter().any(|x| !x.is_finite())
                    || value > self.value + self.config.armijo * (*step) * (*slope)
                {
                    *step *= 0.5;
                    if *step < self.step_floor {
                        self.phase = Phase::Done { converged: false };
                    } else {
                        for ((c, p), d) in candidate.iter_mut().zip(&self.point).zip(direction) {
                            *c = p + *step * *d;
                        }
                        if self.eval_cap.is_some_and(|cap| self.evals >= cap) {
                            self.phase = Phase::Done { converged: false };
                        }
                    }
                    return Ok(None);
                }
                let s = candidate
                    .iter()
                    .zip(&self.point)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>();
                let y = gradient
                    .iter()
                    .zip(&self.gradient)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>();
                let curvature = dot(&s, &y);
                if curvature > 1e-12 {
                    if self.s.len() == self.config.history_size {
                        self.s.remove(0);
                        self.y.remove(0);
                        self.rho.remove(0);
                    }
                    self.s.push(s);
                    self.y.push(y);
                    self.rho.push(1. / curvature);
                }
                self.point = std::mem::take(candidate);
                self.gradient = gradient;
                self.value = value;
                self.values.push(value);
                self.iteration += 1;
            }
            Phase::Done { .. } => {
                return Err(OptimizationError::InvalidConfiguration(
                    "completed optimizer has no pending evaluation".into(),
                ));
            }
        }
        let progress = LbfgsProgress {
            iteration: self.iteration,
            value: self.value,
            rms_gradient: rms_norm(&self.gradient),
            max_gradient: infinity_norm(&self.gradient),
            accepted_steps: self.values.len() - 1,
        };
        self.advance();
        Ok(Some(progress))
    }
    fn advance(&mut self) {
        if self.iteration == self.config.max_iterations || self.expired() {
            self.phase = Phase::Done { converged: false };
            return;
        }
        if self.eval_cap.is_some_and(|cap| self.evals >= cap) {
            self.phase = Phase::Done { converged: false };
            return;
        }
        if infinity_norm(&self.gradient) <= self.config.gradient_tolerance {
            self.phase = Phase::Done { converged: true };
            return;
        }
        let mut direction = lbfgs_direction(&self.gradient, &self.s, &self.y, &self.rho);
        // Without curvature pairs the direction is the bare negative gradient.
        let mut steepest = self.s.is_empty();
        if dot(&self.gradient, &direction) >= 0. {
            direction = self.gradient.iter().map(|x| -x).collect();
            steepest = true;
        }
        let slope = dot(&self.gradient, &direction);
        let policy = self.config.step_policy;
        let mut step = policy.first_trial_step(
            self.config.initial_step,
            !self.s.is_empty(),
            dot(&self.gradient, &self.gradient).sqrt(),
        );
        // A first step scaled by the gradient can start far below the absolute floor: the floor follows it.
        self.step_floor = if policy.first_length.is_some() {
            (step * policy.floor_ratio()).min(STEP_FLOOR)
        } else {
            STEP_FLOOR
        };
        if steepest && let Some(limit) = self.config.max_coordinate_step {
            let largest = infinity_norm(&direction);
            if step * largest > limit {
                step = limit / largest;
            }
        }
        let candidate = self
            .point
            .iter()
            .zip(&direction)
            .map(|(p, d)| p + step * d)
            .collect();
        self.phase = Phase::Trial {
            direction,
            slope,
            step,
            candidate,
        };
    }
    pub fn outcome(&self) -> Option<LbfgsOutcome> {
        if let Phase::Done { converged } = self.phase {
            Some(LbfgsOutcome {
                point: self.point.clone(),
                value: self.value,
                iterations: self.iteration,
                converged,
                history: self.values.clone(),
            })
        } else {
            None
        }
    }
}

/// Driver supplies ordered (value, gradient) results. CPU and GPU drivers can
/// reuse exactly the same state transitions. The future need not be Send,
/// keeping browser GPU handles on the coordinating worker.
pub async fn minimize_batch<F, Fut, C>(
    states: &mut [LbfgsState],
    mut evaluate: F,
    mut cancelled: C,
) -> Result<Vec<LbfgsOutcome>>
where
    F: FnMut(Vec<Vec<f64>>) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<(f64, Vec<f64>)>>>,
    C: FnMut() -> bool,
{
    loop {
        if cancelled() {
            return Err(OptimizationError::Cancelled);
        }
        let mut indices = Vec::new();
        let mut requests = Vec::new();
        for (index, state) in states.iter_mut().enumerate() {
            if let Some(point) = state.request() {
                indices.push(index);
                requests.push(point.to_vec());
            }
        }
        if requests.is_empty() {
            return states
                .iter()
                .map(|s| {
                    s.outcome().ok_or_else(|| {
                        OptimizationError::InvalidConfiguration(
                            "optimizer stopped without a completed state".into(),
                        )
                    })
                })
                .collect();
        }
        let values = evaluate(requests).await?;
        if cancelled() {
            return Err(OptimizationError::Cancelled);
        }
        if values.len() != indices.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: indices.len(),
                received: values.len(),
            });
        }
        // Validate the entire result shape before committing any candidate.
        for (&index, (value, gradient)) in indices.iter().zip(&values) {
            if matches!(states[index].phase, Phase::Initial)
                && (!value.is_finite() || gradient.iter().any(|x| !x.is_finite()))
            {
                return Err(OptimizationError::NonFiniteObjective);
            }
            if gradient.len() != states[index].point.len() {
                return Err(OptimizationError::DimensionMismatch {
                    expected: states[index].point.len(),
                    received: gradient.len(),
                });
            }
        }
        for (index, (value, gradient)) in indices.into_iter().zip(values) {
            states[index].submit(value, gradient)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_line_searches_and_checkpoint_replay() {
        let config = LbfgsConfig {
            initial_step: 1.,
            max_iterations: 100,
            ..Default::default()
        };
        let mut states = [
            LbfgsState::new(&[2.], &config).unwrap(),
            LbfgsState::new(&[3.], &config).unwrap(),
        ];
        let curvature = [1., 100.];
        let mut requests = [0; 2];
        while states.iter().any(|s| s.outcome().is_none()) {
            for (i, s) in states.iter_mut().enumerate() {
                if let Some(point) = s.request() {
                    let x = point[0];
                    let checkpoint = s.clone();
                    requests[i] += 1;
                    let value = 0.5 * curvature[i] * x * x;
                    let gradient = vec![curvature[i] * x];
                    s.submit(value, gradient.clone()).unwrap();
                    // A failed dispatch can repeat the same pending request on CPU.
                    let mut replay = checkpoint;
                    replay.submit(value, gradient).unwrap();
                    assert_eq!(s.request(), replay.request());
                    assert_eq!(s.values, replay.values);
                }
            }
        }
        assert!(requests[1] > requests[0]);
        for s in states {
            let outcome = s.outcome().unwrap();
            assert!(outcome.converged);
            assert!(outcome.point[0].abs() < 1e-4);
            assert!(outcome.history.windows(2).all(|p| p[1] <= p[0]));
        }
    }
    #[test]
    fn a_coordinate_step_limit_shortens_the_steepest_descent_step() {
        // gradient 1,000 at x = 1: an initial step of 0.1 would try x = -99
        let config = LbfgsConfig {
            max_coordinate_step: Some(0.1),
            ..Default::default()
        };
        let mut state = LbfgsState::new(&[1., 0.5], &config).unwrap();
        let start = state.request().unwrap().to_vec();
        state
            .submit(
                500. * start[0] * start[0] + 0.5 * start[1] * start[1],
                vec![1000. * start[0], start[1]],
            )
            .unwrap();
        let first = state.request().unwrap();
        assert!((first[0] - 0.9).abs() < 1e-12, "{first:?}");
        assert!(
            first
                .iter()
                .zip(&start)
                .all(|(a, b)| (a - b).abs() <= 0.1 + 1e-12)
        );
        let mut point = first.to_vec();
        for _ in 0..200 {
            let value = 500. * point[0] * point[0] + 0.5 * point[1] * point[1];
            state
                .submit(value, vec![1000. * point[0], point[1]])
                .unwrap();
            let Some(next) = state.request() else { break };
            point = next.to_vec();
        }
        assert!(state.outcome().unwrap().point[0].abs() < 1e-4);
        assert!(
            LbfgsState::new(
                &[1.],
                &LbfgsConfig {
                    max_coordinate_step: Some(0.),
                    ..Default::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn rejected_trial_keeps_committed_coordinates() {
        let mut state = LbfgsState::new(
            &[1.],
            &LbfgsConfig {
                initial_step: 1.,
                ..Default::default()
            },
        )
        .unwrap();
        state.submit(1., vec![2.]).unwrap();
        let checkpoint = state.point.clone();
        assert!(
            state
                .submit(f64::INFINITY, vec![f64::NAN])
                .unwrap()
                .is_none()
        );
        assert_eq!(state.point, checkpoint);
        assert_eq!(state.iteration, 0);
        assert_eq!(state.request(), Some([0.].as_slice()));
    }
}

#[cfg(test)]
mod step_policy_tests {
    use super::*;

    /// Run a minimisation of `f` and return (outcome, evaluations).
    fn run(
        start: &[f64],
        config: &LbfgsConfig,
        f: impl Fn(&[f64]) -> (f64, Vec<f64>),
    ) -> (LbfgsOutcome, usize) {
        let mut state = LbfgsState::new(start, config).unwrap();
        while let Some(point) = state.request() {
            let (value, gradient) = f(point);
            state.submit(value, gradient).unwrap();
        }
        (state.outcome().unwrap(), state.evaluations())
    }

    /// A badly scaled quadratic: curvature 1 and 400.
    fn quadratic(x: &[f64]) -> (f64, Vec<f64>) {
        (
            0.5 * (x[0] * x[0] + 400. * x[1] * x[1]),
            vec![x[0], 400. * x[1]],
        )
    }

    fn capped(policy: StepPolicy) -> LbfgsConfig {
        LbfgsConfig {
            max_iterations: 12,
            initial_step: 0.05,
            gradient_tolerance: 1e-9,
            step_policy: policy,
            ..Default::default()
        }
    }

    #[test]
    fn the_default_policy_is_the_historical_search_bit_for_bit() {
        // reference: the line search as it was before the policy existed (initial_step at every iteration)
        let config = capped(StepPolicy::default());
        assert_eq!(config.step_policy, StepPolicy::default());
        let (old, evals_old) = run(&[3., 1.], &config, quadratic);
        // a policy that spells the defaults out is the same search
        let spelled = capped(StepPolicy {
            history_step: Some(0.05),
            first_length: None,
            eval_ratio: None,
        });
        let (same, evals_same) = run(&[3., 1.], &spelled, quadratic);
        assert_eq!(old.point, same.point);
        assert_eq!(old.value.to_bits(), same.value.to_bits());
        assert_eq!(old.history, same.history);
        assert_eq!(evals_old, evals_same);
        // and the iteration-by-iteration trial points are those of a hand-rolled initial_step search
        let mut state = LbfgsState::new(&[3., 1.], &config).unwrap();
        let first = state.request().unwrap().to_vec();
        let (v, g) = quadratic(&first);
        state.submit(v, g.clone()).unwrap();
        let trial = state.request().unwrap();
        assert_eq!(trial[0].to_bits(), (3. - 0.05 * g[0]).to_bits());
        assert_eq!(trial[1].to_bits(), (1. - 0.05 * g[1]).to_bits());
    }

    #[test]
    fn the_engine_policy_gets_closer_at_a_capped_call_budget() {
        let (old, evals_old) = run(&[3., 1.], &capped(StepPolicy::default()), quadratic);
        let (new, evals_new) = run(&[3., 1.], &capped(StepPolicy::engine()), quadratic);
        assert!(new.value.is_finite());
        assert!(
            new.value < 1e-2 * old.value,
            "default {} engine {}",
            old.value,
            new.value
        );
        // the call cap is 1.35 per iteration of the cap: ceil(1.35 * 12) = 17 calls at most
        assert!(evals_new <= 17, "{evals_new}");
        assert!(evals_old >= evals_new.min(12));
        assert!(new.history.windows(2).all(|p| p[1] <= p[0]));
    }

    #[test]
    fn a_first_move_is_at_most_the_length_cap_and_a_huge_gradient_still_searches() {
        let config = LbfgsConfig {
            step_policy: StepPolicy {
                first_length: Some(1.0),
                ..Default::default()
            },
            initial_step: 0.05,
            ..Default::default()
        };
        let mut state = LbfgsState::new(&[1., 0.], &config).unwrap();
        let start = state.request().unwrap().to_vec();
        // gradient of length 1e6: the first trial moves 1.0 along -g, not 5e4
        state.submit(5e5, vec![1e6, 0.]).unwrap();
        let first = state.request().unwrap();
        assert!(
            ((first[0] - start[0]).abs() - 1.0).abs() < 1e-12,
            "{first:?}"
        );
        // a steep wall: the objective rises for every move longer than 1e-8, so about 27 halvings of the first trial
        // are rejected before one is acceptable; the absolute floor of 1e-12 would give up after 20
        let mut state = LbfgsState::new(&[1., 0.], &config).unwrap();
        let p = state.request().unwrap().to_vec();
        state.submit(5e5, vec![1e6, 0.]).unwrap();
        let mut accepted = false;
        for _ in 0..60 {
            let Some(x) = state.request().map(|x| x.to_vec()) else {
                break;
            };
            let moved = (p[0] - x[0]).abs();
            let value = if moved < 1e-8 {
                5e5 - 1e3 * moved
            } else {
                5e5 + 1.
            };
            if state.submit(value, vec![1e6, 0.]).unwrap().is_some() && state.evaluations() > 2 {
                accepted = state.outcome().is_none() || state.outcome().unwrap().value < 5e5;
                break;
            }
        }
        assert!(
            accepted,
            "the line search gave up before reaching the tiny acceptable step"
        );
    }

    #[test]
    fn no_progress_ends_the_search_without_an_infinite_loop_or_a_worse_point() {
        // the objective never decreases along any direction: every trial is rejected
        for policy in [StepPolicy::default(), StepPolicy::engine()] {
            let config = capped(policy);
            let mut state = LbfgsState::new(&[0.5], &config).unwrap();
            let mut calls = 0;
            while let Some(point) = state.request() {
                calls += 1;
                assert!(calls < 200, "line search did not terminate");
                let at_start = (point[0] - 0.5).abs() < 1e-300;
                let (value, g) = if at_start {
                    (1.0, vec![1.0])
                } else {
                    (2.0, vec![1.0])
                };
                state.submit(value, g).unwrap();
            }
            let out = state.outcome().unwrap();
            assert_eq!(out.point, vec![0.5]);
            assert_eq!(out.value, 1.0);
            assert!(!out.converged);
        }
    }

    #[test]
    fn invalid_policies_are_refused() {
        for policy in [
            StepPolicy {
                history_step: Some(0.),
                ..Default::default()
            },
            StepPolicy {
                first_length: Some(f64::NAN),
                ..Default::default()
            },
            StepPolicy {
                eval_ratio: Some(-1.),
                ..Default::default()
            },
        ] {
            assert!(LbfgsState::new(&[1.], &capped(policy)).is_err());
        }
    }
}
