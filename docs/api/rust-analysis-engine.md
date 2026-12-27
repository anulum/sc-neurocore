# Rust Analysis Engine

The crate `engine/` holds a Rust counterpart of the spike train analysis in
[`sc_neurocore.analysis`](analysis.md). Each module of `engine/src/analysis/`
is one family of functions. Python reaches them through the compiled module of
the package `sc_neurocore_engine`, where each has the prefix `py_`:

```python
import numpy as np
from sc_neurocore_engine import sc_neurocore_engine as engine

train = np.zeros(1000, dtype=np.int32)
train[::20] = 1
print(engine.py_firing_rate(train, 0.001))
```

```text
50.0
```

## Who calls it

The functions of `sc_neurocore.analysis` compute with NumPy and SciPy unless
a table below says otherwise. Four parts of the package can hand their work to
this engine and choose the fastest backend that is installed: the spike
sorting quality, the dimensionality reductions, GPFA and the integrated
information of `phi_estimation`. A few more use the small helper crate
`spike_stats_core`, which is built apart from this engine.

The tests named `tests/test_*_engine_binding.py` and
`tests/test_spike_stats_*_rust_parity.py` compare the bindings with the
functions of `sc_neurocore.analysis` of the same name. A binding that refuses
its input raises `ValueError` with the reason.

## Crates it uses

| Crate | Purpose |
|-------|---------|
| `rustfft` | Fourier transforms of `spectral` and `lfp` |
| `nalgebra` | Eigenvalues, Cholesky and other factorisations |
| `libm` | Complementary error function of `sorting_quality` |
| `rand`, `rand_chacha`, `rand_distr` | Seeded random numbers of `network` and `surrogates` |

The engine needs neither NumPy nor SciPy nor a LAPACK library for its
computations.

## Only in Rust

These functions have no binding. The first four take a function as an
argument.

| Function | Module |
|----------|--------|
| `significance_bootstrap` | `statistics` |
| `generalized_victor_purpura` | `distance` |
| `time_rescaling_ks_test` | `information` |
| `inhomogeneous_poisson` | `surrogates` |
| `surrogate_trial_shuffle` | `surrogates` |
| `population_rate` | `rate` |
| `lvr`, `isi_entropy` | `variability` |
| `ssm_step_diagonal` | `neural_decoders` |

## Modules

### basic

| Function | Result |
|----------|--------|
| `spike_times` | Times of the spikes (s) |
| `isi` | Intervals between neighbouring spikes (s) |
| `firing_rate` | Mean rate (Hz) |
| `spike_count` | Number of spikes |
| `bin_spike_train` | Spikes in each bin of equal length |

### rate

| Function | Result |
|----------|--------|
| `instantaneous_rate` | Rate (Hz) at each step, smoothed with a Gaussian, a rectangle or a decaying exponential |
| `psth` | Rate in time bins, averaged over trials, and the centres of the bins (ms) |

### variability

| Function | Result | Reference |
|----------|--------|-----------|
| `cv_isi` | Standard deviation of the intervals over their mean | |
| `cv2` | Local coefficient of variation | Holt et al. 1996 |
| `local_variation` | LV: 1 for a Poisson train, 0 for a regular one | Shinomoto et al. 2003 |
| `fano_factor` | Variance of the spike counts in windows over their mean | |
| `lempel_ziv_complexity` | Number of words over `N / log2(N)` | Lempel & Ziv 1976 |
| `approximate_entropy` | ApEn in nats | Pincus 1991 |
| `sample_entropy` | `-ln(A / B)` in nats | Richman & Moorman 2000 |
| `permutation_entropy` | Entropy of the order patterns, from 0 to 1 | Bandt & Pompe 2002 |
| `hurst_exponent` | Scaling exponent of a detrended fluctuation analysis | Peng et al. 1994 |

### correlation

| Function | Result | Reference |
|----------|--------|-----------|
| `cross_correlation` | Normalised cross-correlogram and its lags (ms) | |
| `pairwise_correlation` | Pearson correlation of every two trains | |
| `event_synchronization` | Coincident spikes over the root of the product of the spike counts | Quian Quiroga et al. 2002 |
| `spike_train_coherence` | Magnitude-squared coherence averaged over segments, and frequencies (Hz) | Welch 1967 |
| `spike_time_tiling_coefficient` | Tiling coefficient, which does not depend on the rates | Cutts & Eglen 2014 |
| `covariance_matrix` | Sample covariance of the spike counts | |
| `spike_count_covariance` | The same with windows of a given length | Kohn & Smith 2005 |
| `autocorrelation_time` | Sum of the autocorrelation up to its first negative value (s) | |
| `noise_correlation` | Correlation of the counts without the mean response to the stimulus | Averbeck & Lee 2006 |
| `signal_correlation` | Correlation of the mean responses | |
| `joint_psth` | Covariance of two neurons for every two bins, over trials | Aertsen et al. 1989 |
| `coincidence_index` | Coincidences over their number by chance | Joris et al. 2006 |

### distance

| Function | Result | Reference |
|----------|--------|-----------|
| `van_rossum_distance` | Distance of the trains filtered with an exponential | van Rossum 2001 |
| `victor_purpura_distance` | Least cost to turn one train into the other | Victor & Purpura 1996 |
| `multi_neuron_victor_purpura` | The same for all pairs of trains | |
| `isi_distance`, `isi_profile` | Relative difference of the intervals around each time, its mean in bins | Kreuz et al. 2007 |
| `spike_distance`, `spike_profile` | SPIKE-distance, its mean in bins | Kreuz et al. 2013 |
| `adaptive_spike_distance` | SPIKE-distance with a threshold for short intervals | Satuvuori et al. 2017 |
| `spike_sync`, `spike_sync_profile` | Share of the spikes with a partner, in bins | Kreuz et al. 2015 |
| `schreiber_similarity` | Similarity of the trains filtered with a Gaussian | Schreiber et al. 2003 |
| `hunter_milton_similarity` | Similarity by the nearest spikes | Hunter & Milton 2003 |
| `earth_movers_distance` | Least work to move one distribution of spike times onto the other | Rubner et al. 1998 |
| `spike_distance_matrix` | One of three distances for all pairs of trains | |

### information

| Function | Result | Reference |
|----------|--------|-----------|
| `mutual_information` | Bits that two trains of spike counts share | |
| `transfer_entropy` | Bits from the source to the target, with one bin of the past | Schreiber 2000 |
| `spike_train_entropy` | Bits of the binary words of a train | Strong et al. 1998 |
| `noise_entropy` | Bits that the words keep for the same stimulus | de Ruyter van Steveninck et al. 1997 |
| `stimulus_specific_information` | Bits for each stimulus | Butts 2003 |
| `kozachenko_leonenko_mi` | Mutual information in nats from nearest neighbours | Kraskov et al. 2004 |

### causality

| Function | Result | Reference |
|----------|--------|-----------|
| `pairwise_granger_causality` | Logarithm of the error without the source over that with it | Granger 1969 |
| `conditional_granger_causality` | The same when a third train is known | Geweke 1984 |
| `spectral_granger_causality` | Granger causality of every pair by frequency | Geweke 1982 |
| `partial_directed_coherence` | Coefficients of the model by frequency, over the norm of their column | Baccalá & Sameshima 2001 |
| `directed_transfer_function` | Transfer function by frequency, over the norm of its row | Kamiński & Blinowska 1991 |

### decoding

| Function | Result | Reference |
|----------|--------|-----------|
| `population_vector_decode` | Direction (rad) in each window | Dayan & Abbott 2001 |
| `bayesian_decode` | Stimulus with the largest posterior probability of Poisson counts | Dayan & Abbott 2001 |
| `maximum_likelihood_decode` | The same with equal prior probabilities | |
| `linear_discriminant_decode` | Class of normal data with one covariance in common | |
| `naive_bayes_decode` | Class of independent normal features | Mitchell 1997 |

### neural_decoders

Building blocks of attention and contrastive models. The page
[Neural Decoders](neural_decoders.md) says what the Python classes of the same
module do and do not reproduce.

| Function | Result | Reference |
|----------|--------|-----------|
| `tokenise_spikes` | One token of unit and time for each spike | |
| `sinusoidal_position_encode` | Sines and cosines of the times | Vaswani et al. 2017 |
| `scaled_dot_product_attention` | Attention with the softmax of the scaled products | Vaswani et al. 2017 |
| `gaussian_attention` | Attention with weights from the distances | |
| `infonce_loss` | Contrastive loss of pairs of vectors | van den Oord et al. 2018 |

### network

| Function | Result | Reference |
|----------|--------|-----------|
| `functional_connectivity` | Largest absolute cross-correlation of each pair | |
| `unitary_events` | Bins in which all fire, if that is more frequent than by chance | Grün et al. 2002 |
| `cell_assembly_detection` | Groups that fire together, by the Marčenko-Pastur bound and independent components | Lopes-dos-Santos et al. 2013 |
| `synfire_chain_detection` | Chains of delays that are more frequent than by chance | |

### spade

| Function | Result | Reference |
|----------|--------|-----------|
| `spade_detect` | Closed patterns of spikes with lags of up to `max_lag` bins that repeat more often than in dithered surrogates | Torre et al. 2013 |

Each pattern has the fields `neurons`, `lags`, `count` and `p_value`.

### surrogates

| Function | Result | Reference |
|----------|--------|-----------|
| `surrogate_isi_shuffle` | Intervals in a random order | |
| `surrogate_dither` | Every spike moved by a random time of its own | |
| `surrogate_joint_isi` | Every spike moved within the joint distribution of its two intervals | Louis et al. 2010 |
| `surrogate_bin_shuffling` | Steps inside each bin in a random order | Hatsopoulos et al. 2003 |
| `surrogate_spike_train_shifting` | Whole train shifted round its end | Hatsopoulos et al. 2003 |
| `homogeneous_poisson` | Poisson train of a constant rate | |
| `gamma_process` | Train with gamma-distributed intervals | |
| `compound_poisson_process` | Bursts as a train of single spikes | |

### temporal

| Function | Result | Reference |
|----------|--------|-----------|
| `burst_detection` | First and last time and number of spikes of each burst | |
| `first_spike_latency` | Time of the first spike (s) | |
| `response_onset` | Time (s) of the first step above a baseline | |
| `change_point_detection` | Changes of the rate against a baseline, with cumulative sums | Page 1954 |

### patterns

| Function | Result | Reference |
|----------|--------|-----------|
| `spike_directionality` | How far the first train leads the second, from -1 to 1 | Kreuz et al. 2017 |
| `spike_train_order` | The same for the coincidences of all pairs | Kreuz et al. 2017 |
| `cubic_higher_order` | Third-order cumulant | Nikias & Mendel 1993 |

### spectral

| Function | Result |
|----------|--------|
| `power_spectrum` | Squared Fourier coefficients over the number of steps, and frequencies (Hz) |

### waveform

The functions read one spike waveform with zero as its baseline. The times are
in seconds.

| Function | Result |
|----------|--------|
| `waveform_width` | Time from the trough to the highest sample after it (Bartho et al. 2004) |
| `waveform_amplitude` | Difference of the highest and the lowest sample |
| `waveform_repolarization_slope` | Steepest rise after the trough |
| `waveform_recovery_slope` | Steepest fall after the peak that follows the trough |
| `waveform_halfwidth` | Time between the crossings of half of the depth of the trough, interpolated |
| `waveform_pt_ratio` | Highest sample after the trough over the size of the trough |

### point_process

| Function | Result | Reference |
|----------|--------|-----------|
| `conditional_intensity` | Spikes in the window before each step over its length (Hz) | Tao et al. 2018 |
| `isi_hazard_function` | `h(t) = f(t) / S(t)` (Hz) and the centres of the bins (s) | Gerstner et al. 2014 |
| `isi_survivor_function` | `S(t)`, the share of longer intervals | Tuckwell 1988 |
| `renewal_density` | Density of any later spike over the mean rate | Cox 1962 |

### stimulus

| Function | Result | Reference |
|----------|--------|-----------|
| `spike_triggered_average` | Mean stimulus before a spike | |
| `spike_triggered_covariance` | Covariance of the stimulus before a spike | Schwartz et al. 2006 |
| `spatial_information` | Bits per spike about the position | Skaggs et al. 1993 |
| `place_field_detection` | Start and end of runs of bins with a high rate | O'Keefe & Dostrovsky 1971 |
| `tuning_curve` | Mean rate for each stimulus value and the centres of the bins | Dayan & Abbott 2001 |

A bin that no step falls into has no rate, and a step without a finite position
or value is left out. The page on [analysis](analysis.md) gives the rules.

### lfp

| Function | Result | Reference |
|----------|--------|-----------|
| `phase_locking_value` | Length of the mean unit vector of the phases at the spikes | |
| `spike_field_coherence` | Magnitude-squared coherence averaged over segments, and frequencies (Hz) | Welch 1967 |
| `spike_phase_histogram` | Spikes by phase, from -pi to pi | |

### sorting_quality

| Function | Result | Reference |
|----------|--------|-----------|
| `isolation_distance` | Squared Mahalanobis distance within which there are as many noise as cluster spikes | Harris et al. 2001 |
| `l_ratio` | Chi-squared tails of the noise spikes over the number of cluster spikes | Schmitzer-Torbert et al. 2005 |
| `silhouette_score` | Mean of `(b - a) / max(a, b)` | Rousseeuw 1987 |
| `d_prime` | Distance of the means over the spread along the line between them | Green & Swets 1966 |
| `isi_violation_rate` | Share of intervals below the refractory period | |
| `presence_ratio` | Share of the bins with a spike | |
| `amplitude_cutoff` | Estimated share of spikes too small to be detected | Hill et al. 2011 |
| `snr` | Range of the mean waveform over two standard deviations of the noise | Suner et al. 2005 |
| `nn_hit_rate` | Share of nearest neighbours from the same cluster | Chung et al. 2017 |
| `drift_metric` | Range of the mean amplitude over the recording | |

### dimensionality

| Function | Result | Reference |
|----------|--------|-----------|
| `spike_train_pca` | Projected counts and shares of the variance | |
| `demixed_pca` | Components by conditions by bins and shares of the variance | Kobak et al. 2016 |
| `factor_analysis` | Loadings and the variance of each neuron's own | Rubin & Thayer 1982 |

`py_pca_components`, `py_demixed_components` and `py_factor_loadings` take
matrices that Python has prepared; they are the entry points of the backend
choice.

### gpfa

| Function | Result | Reference |
|----------|--------|-----------|
| `gpfa` | Trajectories, loadings `C`, offsets `d`, noise `R`, timescales (ms), log-likelihoods | Yu et al. 2009 |
| `gpfa_transform` | Trajectories of new trains with fitted parameters | |

`py_gpfa_em` runs the iterations from given start values; it is the entry point
of the backend choice. The timescales are held fixed at two bins.

## Tests

The unit tests stand beside the code. From the folder `engine`:

```bash
cargo test --lib analysis::
cargo test --lib analysis::gpfa   # one module
```

## Times

The benchmark `engine/benches/analysis_bench.rs` measures one or more functions
of every module but `neural_decoders`:

```bash
cargo bench --bench analysis_bench
```

The last stored record is
`benchmarks/results/cloud_epyc_7b12_criterion_2026-04-06.json`, measured on an
AMD EPYC 7B12 on 6 April 2026. Many of the functions compute something else
since then, because they now follow the published definitions, so this page
gives no times until the benchmark has been recorded again.
