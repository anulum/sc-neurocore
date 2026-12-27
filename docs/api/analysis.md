# Spike Train Analysis -- 127 Functions

SC-NeuroCore includes a spike train analysis toolkit: `sc_neurocore.analysis`
exports 127 functions and one class (`SpikeToConceptMapper`). It covers
metrics of the kinds that Elephant, PySpike, SpikeInterface and NeuroTools
provide. The test suite does not compare its results with those libraries,
so this page claims neither completeness nor numerical agreement with them.
The functions need NumPy and SciPy only.

The Rust engine has a counterpart of each `spike_stats` module, and a few
functions here can use it as a faster backend. The page
[Rust Analysis Engine](rust-analysis-engine.md) lists them.

## Quick Start

```python
from sc_neurocore.analysis import (
    firing_rate, cv_isi, fano_factor, cross_correlation,
    power_spectrum, burst_detection, victor_purpura_distance,
    phase_locking_value, spade_detect, gpfa,
)
import numpy as np

# Generate a Poisson spike train
from sc_neurocore.analysis import homogeneous_poisson
train = homogeneous_poisson(rate_hz=50.0, duration_s=10.0)

# Basic statistics
print(f"Rate: {firing_rate(train):.1f} Hz")
print(f"CV(ISI): {cv_isi(train):.2f}")
print(f"Fano factor: {fano_factor(train):.2f}")
```

## Module Reference

### Basic (`spike_stats.basic`)

Spike extraction, ISI computation, rate, count, binning.

The five functions below, `power_spectrum`, and `cv_isi`, `fano_factor` and
`permutation_entropy` from the variability module are defined by
[`sc_neurocore.spike_train_statistics`](spike_train_statistics.md), which ships
in the wheel; this package re-exports them under the names shown here.

| Function | Description |
|----------|-------------|
| `spike_times(train, dt)` | Extract spike times (seconds) from a binary 0/1 array |
| `isi(train, dt)` | Inter-spike intervals (seconds) |
| `firing_rate(train, dt)` | Mean firing rate (Hz) |
| `spike_count(train)` | Total spike count |
| `bin_spike_train(train, bin_size)` | Bin a binary spike train into spike counts per bin |

### Variability (`spike_stats.variability`)

Spike train regularity, complexity, and fractal measures.

| Function | Description |
|----------|-------------|
| `cv_isi(train, dt)` | Coefficient of variation of ISI (CV=1 for Poisson, <1 regular) |
| `cv2(train, dt)` | Local CV2, less sensitive to rate changes (Holt et al. 1996) |
| `local_variation(train, dt)` | Local variation LV (Shinomoto et al. 2003) |
| `lvr(train, dt, refractoriness_ms)` | Revised local variation LvR with a refractoriness constant of 5 ms (Shinomoto et al. 2009) |
| `fano_factor(train, window_ms, dt)` | Fano factor: variance/mean of windowed spike counts |
| `isi_entropy(train, dt, bins)` | Shannon entropy of a histogram between the shortest and the longest interval (bits) |
| `lempel_ziv_complexity(train)` | Number of new words in the train over N/log2(N), near 1 for a random train (Lempel & Ziv 1976) |
| `approximate_entropy(train, m, r_factor)` | Approximate entropy ApEn (Pincus 1991) |
| `sample_entropy(train, m, r_factor)` | Sample entropy SampEn; infinite when no match lasts a step longer (Richman & Moorman 2000) |
| `permutation_entropy(train, order, delay)` | Bandt-Pompe permutation entropy, normalised to [0,1] |
| `hurst_exponent(train, min_window)` | Hurst exponent via detrended fluctuation analysis (Peng et al. 1994) |
| `allan_factor(train, dt, n_scales)` | Allan factor vs window size for fractal clustering detection |
| `rescaled_range(train, min_window)` | Hurst exponent via R/S analysis (Hurst 1951) |
| `complexity_pdf(train, dt, bins)` | Histogram of the intervals as a probability density in 1/s |
| `optimal_bin_width(train, dt)` | Bin width with which a histogram follows the rate best (Shimazaki & Shinomoto 2007) |
| `optimal_kernel_bandwidth(train, dt)` | Bandwidth of a Gaussian kernel for the density of the intervals (Silverman 1986) |

### Rate Estimation (`spike_stats.rate`)

Instantaneous and population firing rate estimation.

| Function | Description |
|----------|-------------|
| `instantaneous_rate(train, dt, kernel, sigma_ms)` | Kernel-smoothed instantaneous rate, one value for each step. `gaussian` and `rectangular` lie around a spike, `exponential` begins at it |
| `population_rate(trains, dt, sigma_ms)` | Population-level instantaneous rate across multiple neurons |
| `psth(trials, bin_ms, dt)` | Peri-stimulus time histogram across trials. The whole steps in `bin_ms` make a bin, and each bin averages the trials that last to its end |

### Distance Metrics (`spike_stats.distance`)

Spike train distance and similarity measures.

| Function | Description |
|----------|-------------|
| `van_rossum_distance(a, b, dt, tau_ms)` | Distance of the trains filtered with an exponential (van Rossum 2001). One spike more or less gives `sqrt(1/2)` |
| `victor_purpura_distance(times_a, times_b, cost_per_s)` | Victor-Purpura 1996 edit distance |
| `isi_distance(a, b, dt)` | ISI-distance: the intervals of both trains around the same time, compared over the recording (Kreuz et al. 2007) |
| `spike_distance(times_a, times_b, t_start, t_end)` | SPIKE-distance: how far the spikes around every time are from the other train, relative to the intervals (Kreuz et al. 2013) |
| `spike_sync(times_a, times_b, t_start, t_end)` | SPIKE-synchronisation: the share of the spikes with a partner in the other train; 1 for two silent trains (Kreuz et al. 2015) |
| `spike_sync_profile(times_a, times_b, n_bins, ...)` | Share of the spikes of each bin that have a partner; NaN in a bin without a spike |
| `spike_profile(times_a, times_b, n_bins, ...)` | Mean SPIKE-distance in each bin; the bins average to `spike_distance` |
| `isi_profile(a, b, dt, n_bins)` | Mean ISI-distance in each bin; the bins average to `isi_distance` |
| `adaptive_spike_distance(times_a, times_b, ..., threshold)` | SPIKE-distance in which shifts between intervals shorter than the threshold count less (Satuvuori et al. 2017) |
| `schreiber_similarity(a, b, dt, sigma_ms)` | Normalised inner product of the trains filtered with a Gaussian (Schreiber et al. 2003) |
| `hunter_milton_similarity(times_a, times_b, tau)` | Mean of `exp(-distance / tau)` to the nearest spike of the other train (Hunter and Milton 2003) |
| `earth_movers_distance(times_a, times_b, ...)` | Least mean time by which the spikes of one train have to move to become the other (Rubner et al. 1998); NaN when only one has spikes |
| `multi_neuron_victor_purpura(times_list, cost)` | All-pairs Victor-Purpura distance matrix |
| `generalized_victor_purpura(times_a, times_b, cost_func)` | Victor-Purpura with arbitrary cost function |
| `spike_distance_matrix(times_list, metric, ...)` | All-pairs distance matrix (`spike_distance`, `spike_sync` or `victor_purpura`); another name is refused |

### Correlation (`spike_stats.correlation`)

Cross-correlation, synchrony, and covariance measures.

| Function | Description |
|----------|-------------|
| `cross_correlation(a, b, max_lag_ms, dt)` | Cross-correlogram between two binary trains |
| `pairwise_correlation(trains, dt)` | Pairwise Pearson correlation matrix across neurons |
| `event_synchronization(a, b, dt, tau_ms)` | Pairs of spikes at most `tau_ms` apart over the geometric mean of the spike numbers (Quian Quiroga et al. 2002) |
| `spike_train_coherence(a, b, dt, segment)` | Magnitude-squared coherence averaged over half-overlapping segments (Welch 1967) |
| `spike_time_tiling_coefficient(a, b, dt, delta_ms)` | Spike time tiling coefficient; a term is 1 where the windows cover the whole recording (Cutts & Eglen 2014) |
| `covariance_matrix(trains, bin_size)` | Sample covariance of the spike counts of all pairs of trains; needs two bins |
| `autocorrelation_time(train, dt, max_lag_ms)` | Sum of the normalised autocorrelation up to the first negative value or the longest lag (s) |
| `noise_correlation(trains, bin_size)` | Correlation of the counts that remain after the mean over the trials; one array of trials by steps per neuron (Averbeck & Lee 2006) |
| `signal_correlation(trains, bin_size)` | Pearson correlation of the responses averaged over the trials |
| `spike_count_covariance(trains, window)` | Windowed spike count covariance (Kohn & Smith 2005) |
| `joint_psth(a, b, bin_size)` | Covariance of the counts of two neurons from trial to trial for each pair of bins; arrays of trials by steps, two trials at least (Aertsen et al. 1989) |
| `coincidence_index(a, b, dt, delta_ms)` | Coincident pairs of spikes relative to the number by chance: 1 for independent trains, without an upper limit (Joris et al. 2006) |

### Spectral (`spike_stats.spectral`)

Spectral analysis of spike trains.

| Function | Description |
|----------|-------------|
| `power_spectrum(train, dt)` | Power spectral density of a binary spike train |

### Temporal Patterns (`spike_stats.temporal`)

Burst detection, latency, onset, and change point analysis.

| Function | Description |
|----------|-------------|
| `burst_detection(train, dt, max_isi_ms, min_spikes)` | Runs of at least `min_spikes` spikes with intervals shorter than `max_isi_ms` |
| `first_spike_latency(train, dt)` | Time to first spike (seconds) |
| `response_onset(train, baseline_steps, dt, threshold_sigma)` | Detect response onset exceeding baseline + threshold |
| `change_point_detection(train, bin_size, threshold, allowance, baseline_bins)` | First bins of a new firing rate, found with cumulative sums against a baseline (Page 1954) |

### Stimulus (`spike_stats.stimulus`)

Spike-triggered analysis and receptive field estimation.

| Function | Description |
|----------|-------------|
| `spike_triggered_average(stimulus, train, window_steps)` | STA: average stimulus in the steps before a spike |
| `spike_triggered_covariance(stimulus, train, window_steps)` | STC: covariance of the stimulus before a spike (Schwartz et al. 2006) |
| `spatial_information(train, positions, n_bins, dt)` | Spatial information in bits per spike (Skaggs et al. 1993) |
| `place_field_detection(train, positions, n_bins, threshold_std, dt)` | Runs of bins with a rate well above the mean, as `(start, end)` |
| `tuning_curve(train, stimulus_values, n_bins, dt)` | Firing rate for each stimulus value (Dayan & Abbott 2001) |

The last three put the steps into equal bins of the position or value. A bin
that no step falls into has no rate: it is NaN in the tuning curve, does not
count in the mean of the place fields and ends a field. A step whose position
is NaN, such as a gap in the tracking, is left out.

### LFP Coupling (`spike_stats.lfp`)

Spike-LFP phase locking, coherence, and phase histograms. Filter the LFP to one band before you ask
for its phase; a constant signal is refused.

| Function | Description |
|----------|-------------|
| `phase_locking_value(train, lfp)` | PLV via Hilbert phase at spike times |
| `spike_field_coherence(train, lfp, dt, segment)` | Magnitude-squared coherence averaged over half-overlapping segments (Welch 1967) |
| `spike_phase_histogram(train, lfp, n_bins)` | Histogram of LFP phase at spike times |

Two independent signals do not have the coherence 0 but about 1 divided by the number of segments.
A shorter `segment` lowers this floor and makes the frequencies coarser.

### Surrogates (`spike_stats.surrogates`)

Surrogate spike train generation for significance testing.

| Function | Description |
|----------|-------------|
| `surrogate_isi_shuffle(train, seed)` | ISI-shuffled surrogate preserving rate + ISI distribution |
| `surrogate_dither(train, dither_ms, dt, seed)` | Spike jittering surrogate (+/- dither window) |
| `surrogate_trial_shuffle(trains, seed)` | Trial-order shuffling destroying trial-to-trial correlation |
| `homogeneous_poisson(rate_hz, duration_s, dt, seed)` | Generate homogeneous Poisson spike train |
| `inhomogeneous_poisson(rate_func, duration_s, dt, seed)` | Time-varying Poisson via thinning (Lewis & Shedler 1979) |
| `gamma_process(rate_hz, shape, duration_s, dt, seed)` | Gamma-renewal process (shape=1 Poisson, >1 regular) |
| `compound_poisson_process(rate_hz, burst_mean, ...)` | Bursts of a Poisson number of spikes at Poisson times (Snyder & Miller 1991), one step per spike |
| `surrogate_joint_isi(train, seed, dither_ms, dt)` | Every spike moves within the joint histogram of the intervals before and after it (Louis et al. 2010) |
| `surrogate_bin_shuffling(train, bin_size, seed)` | Within-bin spike shuffling (Hatsopoulos et al. 2003) |
| `surrogate_spike_train_shifting(train, max_shift, seed)` | Circular shifting surrogate |

### Information Theory (`spike_stats.information`)

Information-theoretic measures for spike trains.

| Function | Description |
|----------|-------------|
| `mutual_information(a, b, bin_size)` | Mutual information between binned spike trains (bits) |
| `transfer_entropy(source, target, bin_size, lag)` | Transfer entropy from source to target (bits) |
| `spike_train_entropy(train, bin_size, word_length)` | Entropy of the binary words of neighbouring bins, in bits per word (Strong et al. 1998) |
| `noise_entropy(train, n_trials, bin_size, word_length)` | Entropy of the words at the same time after the start of a repeat, for a train of repeats of one stimulus (de Ruyter van Steveninck et al. 1997) |
| `stimulus_specific_information(counts, stim_ids)` | Stimulus-specific information in bits, one value per stimulus (Butts 2003) |
| `kozachenko_leonenko_mi(x, y, k)` | Mutual information in nats from the distances to the `k`-th neighbours (Kraskov et al. 2004) |
| `time_rescaling_ks_test(times, rate_func, ...)` | Kolmogorov-Smirnov test whether a rate explains the spike times; NaN with fewer than five spikes (Brown et al. 2002) |

### Causality (`spike_stats.causality`)

Granger causality and directed connectivity. The Python reference validates
positive `bin_size`, `order`, and `n_freqs` domains, rejects non-finite or
non-one-dimensional spike trains before fitting, and requires equal binned
population lengths for frequency-domain estimators. Short VAR histories return
a stable zero-coefficient fallback; singular frequency-domain transfer matrices
leave the affected frequency slice at zero instead of failing during inversion.

| Function | Description |
|----------|-------------|
| `pairwise_granger_causality(source, target, ...)` | Log ratio of the prediction errors without and with the source, for counts without their mean (Granger 1969) |
| `conditional_granger_causality(source, target, cond, ...)` | Conditional GC controlling for a third signal (Geweke 1984) |
| `spectral_granger_causality(trains, bin_size, order, ...)` | The same by frequency, from a two-channel model of every pair (Geweke 1982) |
| `partial_directed_coherence(trains, ...)` | Size of `A(f)` divided by the norm of its column (Baccala & Sameshima 2001) |
| `directed_transfer_function(trains, ...)` | Size of the inverse of `A(f)` divided by the norm of its row (Kaminski & Blinowska 1991) |

**Polyglot boundary.** The maintained runtime path for these estimators is the
Python/NumPy reference above. Generated Julia, Mojo, and Rust safety-note files
near the analysis tree are not benchmark-dispatched causality backends, so this
contract update does not create a new cross-language benchmark artefact.

### Dimensionality Reduction (`spike_stats.dimensionality`)

Low-dimensional projections of population activity.

| Function | Description |
|----------|-------------|
| `spike_train_pca(trains, n_components, bin_size, backend)` | PCA on binned spike count matrix |
| `demixed_pca(trains_by_condition, n_components, ..., backend)` | Directions between the neurons that carry the differences between conditions (Kobak et al. 2016), for one kind of condition and without regularisation. The projections have the shape (components, conditions, bins) |
| `factor_analysis(trains, n_factors, bin_size, n_iter, backend)` | Factor analysis via EM (Rubin & Thayer 1982) |

**Deterministic eigendecomposition.** The covariance eigendecomposition returns
eigenvalues in descending order with **sign-canonicalised** eigenvectors (each
component's largest-magnitude entry is positive), so the projections are
reproducible. Factor analysis starts from the principal components, not
from random numbers, and solves its symmetric positive-definite `M` and `E[zzᵀ]`
systems by Cholesky.

**Polyglot chain.** Each estimator accepts `backend=` over five parity-verified
backends (NumPy / Rust / Julia / Go / Mojo), agreeing to ~1e-13: LAPACK in NumPy
and Julia, the `nalgebra` symmetric solver in Rust, and an accurate cyclic-Jacobi
solver where no LAPACK is linked (Go / Mojo). `backend="auto"` takes the NumPy
code. In the record of 21 June 2026 (`benchmarks/results/bench_dimensionality.json`,
i5-11600K, shielded cores) it was the fastest: Rust ran at about 0.5 of its speed,
Mojo at 0.12, Go at 0.07 and Julia at 0.01. Demixed PCA had another algorithm then,
so these numbers do not describe the present code.

### Decoding (`spike_stats.decoding`)

Neural population decoding algorithms.

| Function | Description |
|----------|-------------|
| `population_vector_decode(trains, directions, window, baseline)` | Direction of the population vector in each window. A neuron votes with its count less its `baseline` (Dayan & Abbott 2001, eq. 3.24) |
| `bayesian_decode(counts, tuning_rates, prior)` | Most probable stimulus for Poisson counts (Dayan & Abbott 2001). The table holds the counts expected in the window, not rates |
| `maximum_likelihood_decode(counts, tuning_rates)` | The same with equal prior probabilities |
| `linear_discriminant_decode(data, labels, test)` | Linear discriminant for normal classes with a common covariance; the sizes of the classes are their prior probabilities |
| `naive_bayes_decode(data, labels, test)` | Gaussian naive Bayes decoder |

### Network (`spike_stats.network`)

Network-level analysis: connectivity, coincidences, assemblies and chains of delays.

| Function | Description |
|----------|-------------|
| `functional_connectivity(trains, max_lag_ms, dt)` | Largest absolute cross-correlation of every pair |
| `unitary_events(trains, bin_size, alpha)` | Bins in which all trains fire, if their number exceeds the Poisson limit of independent trains (Grün et al. 2002) |
| `cell_assembly_detection(trains, bin_size, threshold)` | Assemblies by principal and independent components (Lopes-dos-Santos et al. 2013); `threshold` is in units of an even weight |
| `synfire_chain_detection(trains, dt, max_delay_ms, min_chain_length, alpha)` | Own heuristic: chains of neurons that follow each other at a delay more frequent than chance |

### Point Process (`spike_stats.point_process`)

Point process models and hazard functions.

| Function | Description |
|----------|-------------|
| `conditional_intensity(train, dt, window_ms)` | Rate in the window that ends before each step (Hz); the first value is NaN |
| `isi_hazard_function(train, dt, bins)` | Intervals that end in a bin over those that reach it (Hz); at most `bins` bins of whole steps |
| `isi_survivor_function(train, dt, bins)` | ISI survivor function S(t) = P(ISI > t) |
| `renewal_density(train, dt, bins)` | Density of any later spike after a spike over the mean rate; 1 for a Poisson train |

### Sorting Quality (`spike_stats.sorting_quality`)

Spike sorting quality metrics.

| Function | Description |
|----------|-------------|
| `isolation_distance(cluster, noise, backend)` | Squared Mahalanobis distance within which as many noise spikes lie as the cluster has (Harris et al. 2001) |
| `l_ratio(cluster, noise, backend)` | Expected number of cluster spikes at least as far out as the noise spikes, from the chi-squared distribution, per cluster spike (Schmitzer-Torbert et al. 2005) |
| `silhouette_score(features, labels)` | Mean silhouette score; 0 for a point alone in its cluster (Rousseeuw 1987) |
| `d_prime(cluster_a, cluster_b)` | Distance of the cluster means over the spread along the line between them (Green & Swets 1966) |
| `isi_violation_rate(train, dt, refractory_ms)` | Fraction of the intervals shorter than the refractory period, not the share of foreign spikes of Hill et al. (2011) |
| `presence_ratio(train, n_bins)` | Fraction of `n_bins` equal parts of the recording with at least one spike |
| `amplitude_cutoff(amplitudes, bins)` | Estimated share of all spikes that was too small to be detected, up to 0.5, from the symmetry of the amplitudes (Hill et al. 2011) |
| `snr(waveforms)` | Height of the mean waveform over twice the noise (Suner et al. 2005, Kelly et al. 2007) |
| `nn_hit_rate(cluster, noise, k)` | Mean share of the `k` nearest neighbours that belong to the cluster (Chung et al. 2017) |
| `drift_metric(waveforms, timestamps, n_bins)` | Range of the mean amplitudes of `n_bins` successive parts over their mean |

**Mahalanobis kernel.** `isolation_distance` and `l_ratio` share one numerically
optimal kernel for the squared Mahalanobis distance
`(x-μ)ᵀ Σ⁻¹ (x-μ)`. The regularised cluster covariance `Σ = L Lᵀ` is Cholesky-
factorised once and the quadratic form is obtained by a triangular solve
`L z = x-μ` followed by `Σ z²` — the covariance is never inverted explicitly,
which is both more accurate for ill-conditioned cluster covariances and cheaper
than forming `Σ⁻¹` and multiplying.

**Polyglot chain.** `isolation_distance(..., backend=...)` and
`l_ratio(..., backend=...)` run the same Cholesky kernel across five backends
(NumPy / Rust / Julia / Go / Mojo), agreeing with the NumPy reference to
floating-point round-off (~1e-13). `backend="auto"` prefers the Rust engine (the
always-available compiled path) and otherwise falls back to the NumPy reference;
`"python"`, `"rust"`, `"julia"`, `"go"` and `"mojo"` force a specific path. On
the reference workload (`benchmarks/bench_sorting_quality.py`, i5-11600K,
shielded cores 10–11; 64-point cluster, 256 noise points, 12 features) the
compiled backends beat NumPy — Mojo ~4.6×, Go ~3.8×, Rust ~1.9× — while the
Julia path is dominated by per-call interop overhead on this small workload
(~0.5×). These times were taken before the L-ratio summed chi-squared
probabilities. Degenerate inputs (`n_cluster < 2`, fewer noise points than the cluster
size for the isolation distance, or empty noise for the L-ratio) return `nan`
before any backend runs.

### Waveform (`spike_stats.waveform`)

Spike waveform shape analysis.

| Function | Description |
|----------|-------------|
| `waveform_width(waveform, dt)` | Trough-to-peak width in seconds (Bartho et al. 2004) |
| `waveform_amplitude(waveform)` | Peak-to-trough amplitude |
| `waveform_repolarization_slope(waveform, dt)` | Max dV/dt after trough (Bean 2007) |
| `waveform_recovery_slope(waveform, dt)` | dV/dt during return to baseline (Bean 2007) |
| `waveform_halfwidth(waveform, dt)` | Time between the crossings of half of the depth of the trough (Bartho et al. 2004) |
| `waveform_pt_ratio(waveform)` | Peak-to-trough ratio (Bartho et al. 2004) |

### Statistics (`spike_stats.statistics`)

Significance testing.

| Function | Description |
|----------|-------------|
| `significance_bootstrap(func, a, b, n_surrogates, seed)` | Permutation test whether a statistic of two trains is larger than by chance |

### Patterns (`spike_stats.patterns`)

Spike directionality, ordering, and higher-order patterns.

| Function | Description |
|----------|-------------|
| `spike_directionality(times_a, times_b, ...)` | Share of the spikes of A that lead a coincident spike of B, minus the share that follows one (Kreuz et al. 2017) |
| `spike_train_order(times_list, ...)` | Spike Train Order of all pairs of trains, averaged over the spikes of both (Kreuz et al. 2017) |
| `cubic_higher_order(train, dt, max_lag)` | Third-order cumulant for the lags 0 to `max_lag - 1` in steps; its Fourier transform is the bispectrum (Nikias & Mendel 1993) |

### SPADE (`spike_stats.spade`)

Spike Pattern Detection and Evaluation (Torre et al. 2013; with lags Quaglio et al. 2017). The search takes
all lags up to `max_lag` bins and is repeated on every surrogate. It refuses fewer surrogates than any
pattern would need to be significant.

| Function | Description |
|----------|-------------|
| `spade_detect(trains, bin_ms, dt, min_support, ...)` | Patterns with fixed lags that repeat more often than in surrogates with moved spikes |

### GPFA (`spike_stats.gpfa`)

Gaussian Process Factor Analysis (Yu et al. 2009). Deterministic PCA
initialisation and a five-language EM chain (NumPy / Rust / Julia / Go / Mojo)
that agree to floating-point round-off. See **[GPFA -- deterministic init and
polyglot EM](gpfa.md)** for the algorithm, the backend contract and the
benchmark.

| Function | Description |
|----------|-------------|
| `gpfa(trains, n_latents, bin_ms, dt, max_iter, ..., backend)` | Extract smooth latent trajectories via EM with SE-GP priors |
| `gpfa_transform(new_trains, params, bin_ms, dt)` | Project new data using learned GPFA parameters |
| `gpfa_pca_init(Y, n_latents, bin_ms)` | Deterministic PCA initialisation shared by every backend |

## Explainability

::: sc_neurocore.analysis.explainability

## Integrated Information (Phi*)

`phi_star(...)` and `phi_from_spike_trains(...)` are exported from
`sc_neurocore.analysis` as the public analysis package surface. `phi_star(...)`
computes the integrated information that Barrett and Seth (2011) define for
Gaussian time series. A cut divides the channels into two parts. It loses the
information that the present of the whole has about its past, less the same
information of the two parts. All cuts are compared by this loss divided by the
smaller entropy of the parts, and the result is the loss at the weakest cut in
nats. It does not depend on the order of the channels. Every channel doubles the
number of cuts, and at most 32 channels are taken.

The entropy depends on the unit of the data. With more than two channels, data in
which a part has no entropy above zero are refused; one channel needs a variance
above 0.0585. Spike counts reach it in wider bins. This is an analysis metric, not
a claim about consciousness or intrinsic causal power. Oizumi et al. (2016) call
another measure Phi*.

Each Gaussian mutual information is a difference of covariance
**log-determinants** taken from Cholesky factors
(`MI = 0.5 (log|Cov_X| + log|Cov_Y| - log|Cov_XY|)`). Summing log-determinants is
the numerically stable form of the determinant ratio: the naive product of raw
determinants underflows for larger channel counts, where the log-determinant form
stays exact.

`phi_from_spike_trains(...)` bins binary spike trains into spike counts and
then applies `phi_star(...)` at the requested lag. It searches the weakest cut
into two parts, not every partition that integrated information theory considers.

**Polyglot chain.** `phi_star(..., backend=...)` runs the same estimator across
five backends (NumPy / Rust / Julia / Go / Mojo), agreeing to floating-point
round-off. `backend="auto"` prefers the Rust engine when present, otherwise the
NumPy reference. `benchmarks/results/bench_phi.json` was recorded with an earlier
algorithm that tried fewer cuts, so it gives no speed for the present code.

The public contract is tested as follows:

- the loss at the weakest cut equals the one from linear regressions over all cuts;
- a channel that follows another shares the information of a Gaussian pair;
- a channel without couplings can be cut off, wherever it stands;
- the order of the channels does not matter;
- single-channel, constant and too-short inputs return `0.0`;
- counts of spike trains give the value of their bins;
- unusable data are refused with a reason;
- the Rust, Julia, Go and Mojo backends match the NumPy reference (gated parity
  tests).

::: sc_neurocore.analysis.phi_estimation.phi_star

::: sc_neurocore.analysis.phi_estimation.phi_from_spike_trains
