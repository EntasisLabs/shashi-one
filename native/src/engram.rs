// Conditional edge probabilities from native V11, plus request-local feedback.
// No verifier state is mutated here. The policy can only propose a token.
use serde_json::json;
const BINS: usize = 9;
const BREAKS: [f32; BINS - 1] = [0.25, 0.5, 1., 1.5, 2., 3., 4., 6.];
fn bucket(gap: f32) -> usize {
    BREAKS.partition_point(|&b| gap >= b)
}
include!("priors.rs");
pub fn prior_next(d: usize, gap: f32) -> f32 {
    PRIOR[d][bucket(gap)][2]
}

#[derive(Clone, Copy, Default)]
pub struct Edge {
    pub top: u32,
    pub alt: u32,
    pub gap: f32,
    pub key: [u64; 2],
    pub token: u32,
    pub probability: f32,
    pub next: f32,
    pub prior: f32,
}
#[derive(Clone, Copy)]
struct Outcome {
    edge: Edge,
    parent: u32,
    actual: u32,
    depth: usize,
}
#[derive(Default)]
pub struct Engram {
    // Outcome history is discarded at the end of each call to generate.
    memory: Vec<Outcome>,
    // Decayed residuals for P(next match | current edge survived).
    continuation: [[f32; 2]; 2],
    pub stats: Stats,
}
#[derive(Default)]
pub struct Stats {
    pub rounds: [usize; 4],
    pub drafted: usize,
    pub switches: usize,
    pub recalled: usize,
    pub observed: usize,
    pub correct: usize,
    pub redirects: usize,
    pub brier: f64,
    pub prior_loss: f64,
    pub forecasts: [usize; 3],
    pub survived: [usize; 3],
    pub expected: [f64; 3],
    pub scores: [[usize; 2]; 10],
}
impl Stats {
    pub fn json(&self) -> serde_json::Value {
        if self.rounds.iter().sum::<usize>() == 0 {
            return serde_json::Value::Null;
        }
        json!({"rounds":self.rounds,"redirects":self.redirects,"generated":self.drafted,"switched":self.switches,"recalled":self.recalled,
        "observed":self.observed,"correct":self.correct,"brier_sum":self.brier,"prior_loss":self.prior_loss,
        "forecasts":self.forecasts,"survived":self.survived,"expected":self.expected,"bins":self.scores})
    }
}
fn distance(a: [u64; 2], b: [u64; 2]) -> u32 {
    (a[0] ^ b[0]).count_ones() + (a[1] ^ b[1]).count_ones()
}
impl Engram {
    pub fn predict(&mut self, mut e: Edge, depth: usize, parent: u32, learn: bool) -> Edge {
        let [p, q, next] = PRIOR[depth][bucket(e.gap)];
        // Bayes update with a finite prior, not a permanent blacklist. Only
        // similar hidden states in this request can override a close call.
        let mut mass = 3.0;
        let mut wins = mass * p;
        let mut runner = mass * q;
        if learn {
            for (age, m) in self.memory.iter().rev().take(192).enumerate() {
                let d = distance(m.edge.key, e.key);
                if d > 32 {
                    continue;
                }
                let same = m.edge.top == e.top || m.edge.top == e.alt;
                if !same && m.parent != parent {
                    continue;
                }
                if !same && d > 16 {
                    continue;
                }
                let mut w = (33 - d) as f32 / 24.0 / (1. + age as f32 / 64.);
                if m.parent == parent {
                    w *= 1.5;
                }
                if m.depth != depth {
                    w *= 0.6;
                }
                if m.actual == e.top {
                    wins += w;
                } else if m.actual == e.alt {
                    runner += w;
                } else if !same {
                    continue;
                }
                mass += w;
            }
        }
        self.stats.drafted += 1;
        if mass > 3.0 {
            self.stats.recalled += 1;
        }
        let switch = runner > wins + 0.25 && e.gap <= 1.0 && mass > 3.0;
        self.stats.switches += usize::from(switch);
        e.token = if switch { e.alt } else { e.top };
        e.probability = if switch { runner } else { wins } / mass;
        e.next = next;
        if learn && depth < 2 {
            let [sum, weight] = self.continuation[depth];
            e.next = (next + sum / (12. + weight)).clamp(0.05, 0.99);
        }
        e.prior = if switch { q } else { p };
        e
    }
    // A label is valid only if the full preceding proposal prefix reached
    // this row. The verifier's bonus also labels a proposed but pruned tail.
    pub fn reinforce(&mut self, root: u32, edges: &[Edge], choices: &[u32], submitted: usize) {
        self.stats.rounds[submitted] += 1;
        let mut parent = root;
        let mut survival = 1.;
        for (d, e) in edges.iter().enumerate() {
            survival *= e.probability as f64;
            self.stats.forecasts[d] += 1;
            self.stats.expected[d] += survival;
        }
        for (d, (&edge, &actual)) in edges.iter().zip(choices).enumerate() {
            let hit = usize::from(edge.token == actual);
            let bin = ((edge.probability * 10.) as usize).min(9);
            self.stats.scores[bin][0] += 1;
            self.stats.scores[bin][1] += hit;
            self.stats.observed += 1;
            self.stats.correct += hit;
            self.stats.survived[d] += hit;
            // Reaching d proves d-1 survived. Unseen tails give no reward.
            if d > 0 {
                let prior = PRIOR[d - 1][bucket(edges[d - 1].gap)][2];
                let [sum, weight] = &mut self.continuation[d - 1];
                *sum = 0.96 * *sum + hit as f32 - prior;
                *weight = 0.96 * *weight + 1.;
            }
            self.stats.brier += (edge.probability as f64 - hit as f64).powi(2);
            self.stats.prior_loss += (edge.prior as f64 - hit as f64).powi(2);
            self.memory.push(Outcome {
                edge,
                parent,
                actual,
                depth: d,
            });
            if hit == 0 {
                break;
            }
            parent = actual;
        }
    }
}
// Cost of one more verifier row after the root, in milliseconds. The
// drafter's cost is sunk once an edge is available, not before requesting it.
const ROW: [f32; 3] = [3.02, 3.67, 8.76];
const DRAFT: f32 = 2.74;
const TOKEN_MS: f32 = 25.;
pub fn submit(d: usize, survival: f32) -> bool {
    survival * TOKEN_MS >= ROW[d]
}
pub fn extend(d: usize, survival: f32, next: f32) -> bool {
    d < 2 && survival * next * TOKEN_MS >= ROW[d + 1] + DRAFT
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Edge {
        Edge {
            top: 7,
            alt: 8,
            gap: 0.,
            key: [5, 2],
            ..Edge::default()
        }
    }
    #[test]
    fn only_reached_edges_learn() {
        let mut m = Engram::default();
        let e = m.predict(sample(), 0, 1, true);
        m.reinforce(1, &[e, e, e], &[7, 8, 7, 9], 3);
        assert_eq!(m.memory.len(), 2);
        assert_eq!(m.stats.survived, [1, 0, 0]);
        assert_eq!(m.stats.forecasts, [1, 1, 1]);
    }
    #[test]
    fn feedback_is_local_and_can_reverse() {
        let mut m = Engram::default();
        let first = m.predict(sample(), 0, 1, true);
        assert_eq!(first.token, 7);
        for _ in 0..4 {
            m.reinforce(1, &[first], &[8], 1);
        }
        let changed = m.predict(sample(), 0, 1, true);
        assert_eq!(changed.token, 8);
        assert_eq!(
            m.predict(
                Edge {
                    key: [!5, !2],
                    ..sample()
                },
                0,
                1,
                true
            )
            .token,
            7
        );
        assert_eq!(Engram::default().predict(sample(), 0, 1, true).token, 7);
        for _ in 0..8 {
            m.reinforce(1, &[changed], &[7], 1);
        }
        assert_eq!(m.predict(sample(), 0, 1, true).token, 7);
    }
    #[test]
    fn only_observed_continuations_adjust_depth() {
        let mut m = Engram::default();
        let first = m.predict(sample(), 0, 1, true);
        m.reinforce(1, &[first, first], &[9, 7], 2);
        assert_eq!(m.continuation[0], [0., 0.]);
        m.reinforce(1, &[first, first], &[7, 9], 2);
        assert!(m.predict(sample(), 0, 1, true).next < first.next);
        assert_eq!(m.predict(sample(), 0, 1, false).next, first.next);
    }
    #[test]
    fn paths_cost_more_as_they_grow() {
        assert!(extend(0, 0.95, 0.9));
        assert!(!extend(1, 0.35, 0.9));
        assert!(!submit(2, 0.2));
        assert!(!extend(2, 1., 1.));
    }
}
