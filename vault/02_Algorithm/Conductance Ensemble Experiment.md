# Conductance Ensemble Experiment

Last reviewed: 2026-10-12
Status: Proposed design; no solves performed.

The user requests conductance comparison and repeated Lompe event solves with
complete paired Hall/Pedersen realizations. Detailed design owner:
`../icAnalyzer/vault/02_Algorithm/Lompe Conductance Ensemble Experiment Plan.md`
(path from this repository root).

Live primary source branch: time_and_kalman at c3b3db3, initially tracked-clean;
protected main untouched. Candidate notebook event: 2012-04-05 02:00–02:05 UT,
Kp 4, fitted Hardy conductance plus EUV. All three sample HDF files are present.
Observation counts remain to be audited. Use current solve_steady_state and
explicit regularization; historical run_inversion in the notebook is inert in
the current model. The full-day demo script's Kp 4 variable/literal 5 mismatch
must not propagate into the experiment.

Freeze observations, errors, weights, grid, coordinate mapping, exterior
support, solar/background composition and mathematical regularization across
the baseline, mean-conductance and member solves. Check member-dependent
regularization normalization and rebuild conductance-dependent design matrices.
Keep this steady-state comparison separate from Käki/Kalman development.

Select whole paired physical members or decode saved latent draws. No Gaussian
conductance assumption is required. Equal-weight solutions describe prior
sensitivity; a posterior requires data-conditioned conductance and conditional
state uncertainty. Pointwise quantile maps may not be realizable joint members.

Source, interval and exterior policy remain unconfirmed. Proposed next step:
support audit and conductance comparison adapter, then one baseline solve and
20 paired pilot members in isolated outputs. No expensive demo was executed.
