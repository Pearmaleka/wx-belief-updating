# Theory notes

Notation: one valid time and one grid point. p_j is the belief at lead j days (j = 1 newest). It is the
infinite-ensemble probability of an event, or, in the continuous case, the predictive mean m_j with predictive
variance v_j. A step goes from the older forecast j+1 to the newer j: d_j = p_j - p_{j+1}.

## 1. Identities for rational forecasts

If p_j = P(E | F_j) for a growing information set F_{j+1} ⊂ F_j, then p is a martingale and E[d_j | F_{j+1}] = 0.
This gives four identities.

- **Binary (Augenblick and Rabin 2021).** With u(p) = p(1 - p),

      E[d_j^2] = E[u(p_{j+1}) - u(p_j)],   since d^2 - (u_{j+1} - u_j) = d (1 - 2 p_{j+1}) and E[d | F_{j+1}] = 0.

- **Continuous (law of total variance).** v_{j+1} = E[v_j | F_{j+1}] + Var(m_j | F_{j+1}), so

      E[d_j^2] = E[v_{j+1} - v_j].

- **Last step.** E[(o - p_1)^2] = E[u(p_1)] for events, and E[(y - m_1)^2] = E[v_1] (spread-skill).
- **Revision tests.** CG: E[(y - m_j) d_j] = 0. Revision autocorrelation: E[d_j d_{j+1}] = 0.

The first two identities use no observations. Their expectation is still taken under the true distribution of
the belief paths, which is what makes them a test.

## 2. Finite ensembles

Members are conditionally i.i.d. draws from the system's predictive distribution, and different inits use
independent draws. Split the K members into independent halves A and B. Then:

- E[dA dB] = E[d^2];
- E[(aA (1 - bB) + bB (1 - aA)) / 2] = E[u(p)];
- E[(1/2)(s2A + s2B + (mA - mB)^2)] = v, with s2 the population variances within each half.

Unbiasedness only needs the halves to be independent and identically distributed given the init. It does not
need the members inside a half to be independent, and it does not need independence across inits.

**Naive bias.** Write U_j = E[u(p_j)] and R_j = U_{j+1} - U_j. The full-ensemble frequency p̂ has

    E[(Δp̂)^2] = E[d^2] + (U_j + U_{j+1}) / K,      E[û] = (1 - 1/K) U.

So, under rationality, the naive normalized excess movement is biased by about (R_j + U_j + U_{j+1}) / (K R_j).
That is roughly 2U / (K R), because R ≪ U on a 24-hour step. On T850 2020, 2U/R ≈ 25-28. This matches the
observed naive values of +3.5 at K = 8 and +0.3-0.5 at K = 50 (results/ensemble_size_*.json).

## 3. Static miscalibration

Continuous version, with rational means but every reported variance scaled by s^2: NEMc = 1/s^2 - 1.
Over-confidence (s < 1) therefore looks like excess movement.

Static amplitude error (scaled updates). Write each reported anomaly m'_j = γ m_j. Then:

- revisions scale by γ, so with rational variances NEMc = γ^2 - 1;
- because the level m_j is orthogonal to the martingale increment, the CG slope is β = (1 - γ) / γ.

The data roughly follow this one-parameter link from the truth-free NEM to the truth-based β:

| | predicted β | observed median β |
|---|---|---|
| NeuralGCM T850 | +0.14 | +0.18 |
| NeuralGCM Z500 | +0.16 | +0.14 |
| GenCast T850 | -0.04 | -0.03 |

The per-lead recalibration in `experiments/mechanism.py` removes bias, amplitude and spread separately at each
lead. What remains after it is a dynamic violation: the path between runs is inconsistent even though every lead
is calibrated.

## 4. Dynamic violation and the CG slope

Assume the spread is calibrated at every lead (v_j = E[(y - m_j)^2]). Then

    MSE_{j+1} - MSE_j = E[d^2] + 2 E[(y - m_j) d] = E[d^2] (1 + 2β),

so

    NEMc = E[d^2] / (MSE_{j+1} - MSE_j) - 1 = -2β / (1 + 2β).

Under calibrated spread, the truth-free statistic and the truth-based slope therefore measure the same thing.
Without calibration, NEM also contains the spread error (section 3), and the recalibration separates the two.

## 5. Corrections

The one-step correction p* = p_j + λ d_j has Brier score BS - 2λC + λ^2 M, with C = E[(o - p_j) d_j] and
M = E[d_j^2]. It is minimised at λ* = C / M = β, with gain C^2 / M = β^2 M. The gain is quadratic in β and
proportional to the movement M, which is small next to the Brier score. That is why the violations are
statistically sharp but worth only 0.2-0.3% of Brier.

A time-lagged ensemble with equal weights is the special case λ = -1/2 (one previous run). It helps only when
β < -1/4 in the infinite-ensemble sense; beyond that, a lagged ensemble's gain comes from the larger sample.
