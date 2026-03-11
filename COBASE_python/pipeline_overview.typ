#set page(margin: 2cm)
#set text(font: "New Computer Modern", size: 11pt)
#set heading(numbering: "1.1")
#set par(justify: true)
#set math.equation(numbering: "(1)")

#align(center)[
  #text(size: 20pt, weight: "bold")[COBASE Pipeline Overview]
  #v(0.5em)
  #text(size: 12pt)[Copula-Based Ensemble Post-Processing]
  #v(0.3em)
  #text(size: 10pt, style: "italic")[Technical Documentation]
]

#v(1em)

#outline(indent: 1.5em, depth: 3)

#pagebreak()

= Introduction

COBASE transforms raw ensemble weather forecasts into spatially coherent probabilistic forecasts through four stages:

+ *UVPP*: calibrate each station individually using EMOS
+ *MVPP*: restore spatial dependencies using copulas and ranking methods
+ *Statistical Testing*: Diebold-Mariano tests comparing methods
+ *Visualization*: plots and tables

```
preprocess_all(config, file_name, obs_columns, ens_regex)
run_multivariate(config)
create_all_plots(config)
```

= Univariate Post-Processing (UVPP)

EMOS fits a predictive normal distribution $N(mu, sigma^2)$ per station using a 30-day rolling window. Parameters:

$ mu = a + b^2 dot overline(x)_"ens" $ <eq-emos-mean>

$ sigma^2 = c^2 + d^2 dot s^2_"ens" $ <eq-emos-var>

Optimized by minimizing CRPS via BFGS:

$ "CRPS"(N(mu, sigma^2), y) = sigma [ z(2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ] $ <eq-crps>

where $z = (y - mu) / sigma$.

```
data = load_data(config, file_name)
uvpp = compute_uvpp(config, data, ...)
transformed_data = transform_data(config, data, ...)
sim_matrix = compute_sim_matrix(config, data, ...)
```

After fitting, data is reshaped into 3D arrays.

The similarity matrix for SimSchaake uses ensemble mean and spread distance:

$ "Sim"(t, t') = exp(-sqrt(1/d sum_(j=1)^d (overline(x)_(t,j) - overline(x)_(t',j))^2 + 1/d sum_(j=1)^d (s_(t,j) - s_(t',j))^2)) $ <eq-sim>

= Multivariate Post-Processing (MVPP)

All methods output shape $(n_"out", m_"out", d)$.

== EMOS Samples

Two variants provide calibrated marginals without spatial structure:

- *EMOS-Q*: quantiles at $q_k = k/(m+1)$, then $x_k = Phi^(-1)(q_k; mu, sigma)$
- *EMOS-R*: $m$ random draws from $N(mu, sigma)$

```
# EMOS-Q
qlevels = [1..m] / (m + 1)
mvppout[t, :, j] = norm.ppf(qlevels, mu[t,j], sigma[t,j])
# EMOS-R
mvppout[t, :, j] = norm.rvs(mu[t,j], sigma[t,j], size=m)
```

== Reordering Methods

Take calibrated EMOS samples and *reorder* them to match a dependence template.

=== ECC (Ensemble Copula Coupling)

Uses the raw ensemble's rank structure as the template.

```
for each day t, dimension j:
    ranks = rank(ensfc[t, :, j])       # raw ensemble ranks
    mvppout[t, :, j] = emos_q[t, ranks, j]  # reorder EMOS by ranks
```

=== Schaake Shuffle (SSh-I14)

Uses historical observations from a $plus.minus$14-day calendar window across years as the rank template.

```
for each day t:
    central_days = [t, t±365, t±730, ...]
    pool = [day ± 14 for day in central_days]
    obs_IDs = random_sample(pool, size=m)
    for each dimension j:
        ranks = rank(obs_all[obs_IDs, j])
        mvppout[t, :, j] = emos_q[t, ranks, j]
```

=== Similarity Schaake Shuffle (SimSchaake)

Same as SSh, but selects the $m$ most similar historical days using the similarity matrix.

```
for each day t:
    sorted_idx = argsort(-sim_matrix[t, :])  # most similar first
    sorted_idx = remove(self, first 30)       # skip UVPP window
    obs_IDs = sorted_idx[:m]
    for each dimension j:
        ranks = rank(obs_all[obs_IDs, j])
        mvppout[t, :, j] = emos_q[t, ranks, j]
```

== Copula Methods

All copula methods use plain multivariate copulas, matching R's `copula` package. The Gaussian copula has a full $d times d$ correlation matrix; the Archimedean copulas have a single shared parameter $theta$ governing all pairwise dependencies.

=== Latent Observation Engine

All observation-based copula methods share a common engine:

```
def mvpp_latent_obs(copula_function, training_window):
    for each test day t:
        obs_train = obs[t-30 : t]
        pp_train  = emos_params[t-30 : t]
        # To latent Gaussian space
        z = (obs_train - pp_train.mu) / pp_train.sigma
        u = norm.cdf(z)                       # pseudo-uniform
        # Fit copula and sample
        samples = copula_function(u, output_dim)
        # Back to original scale
        mvppout[t] = norm.ppf(samples, mu[t], sigma[t])
```

=== CopGCA (Gaussian Copula Approximation)

Fits a plain multivariate Gaussian copula with unstructured correlation matrix via Kendall's tau inversion (matching R's `fitCopula(normalCopula(dim=d, dispstr="un"), method="itau")`). For each pair $(i, j)$, compute Kendall's $tau_(i j)$ and convert to Gaussian copula correlation $rho_(i j) = sin(pi/2 dot tau_(i j))$. The resulting matrix is made positive-definite if needed.

```
# Fit: pairwise Kendall's tau -> Gaussian correlation matrix
for each pair (i, j):
    tau = kendalltau(u_train[:, i], u_train[:, j])
    corr[i, j] = sin(pi/2 * tau)
if not pos_definite(corr): corr = nearest_pd(corr)

# Sample: Gaussian copula + normal margins (= R's mvdc + rMvdc)
z = mvnormal(0, corr, size=m)
u = norm.cdf(z)
mvppout[t, :, j] = norm.ppf(u[:, j], mu[j], sigma[j])
```

=== Archimedean Copulas (Clayton, Frank, Gumbel)

Fits a plain $d$-dimensional Archimedean copula with a single parameter $theta$ (matching R's `fitCopula(claytonCopula(dim=d), method="itau")`). Unlike the Gaussian copula which has a separate $rho$ per pair, Archimedean copulas use one shared $theta$ for all pairs --- estimated from the average pairwise Kendall's tau:

$ tau_"avg" = 1 / binom(d, 2) sum_(i < j) tau_(i j) $

Then inverted via the family-specific $tau$--$theta$ relationship:

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, left, left),
    stroke: 0.5pt,
    [*Copula*], [*$tau arrow theta$ inversion*], [*Valid when*],
    [Clayton], [$theta = 2 tau / (1 - tau)$], [$tau > 0$],
    [Gumbel], [$theta = 1 / (1 - tau)$], [$tau > 0, theta >= 1$],
    [Frank], [Numerical inversion via Debye function], [$tau != 0$],
  ),
  caption: [Archimedean parameter estimation via Kendall's tau],
)

Sampling uses the Marshall-Olkin algorithm (Gamma mixing for Clayton, stable distribution for Gumbel, logarithmic series for Frank). Falls back to independent marginals if fitting or parameter validation fails.

```
# Fit: average Kendall's tau -> single theta
tau_avg = mean of all pairwise kendalltau(u_train)
theta = invert_tau_theta(tau_avg, method)

# Sample: Marshall-Olkin algorithm
u_sample = sample_archimedean(method, theta, d, m)
mvppout[t, :, j] = norm.ppf(u_sample[:, j], mu[j], sigma[j])
```

=== COBASE Shuffle

The key innovation --- rank copula output, reorder EMOS-Q samples by those ranks:

```
for each day t, dimension j:
    ranks = rank(copula_out[t, :, j])
    mvppout[t, :, j] = emos_q[t, ranks, j]
```

Result: samples with both calibrated marginals _and_ copula-derived dependence. Named `COBASE-{Method}-Q`.

== Ensemble Window Copula (EnsWin)

Fits a plain Gaussian copula (via Kendall's tau, same as CopGCA) on raw ensemble members from the past $i$ days instead of observations. Always uses the COBASE approach: fit copula $arrow$ sample $arrow$ rank $arrow$ reorder EMOS-Q.

```
for each test day t:
    ens_pooled = ensfc[t-i+1 : t+1].reshape(-1, d)  # i*m rows
    for each dimension j:
        u[:, j] = rank(ens_pooled[:, j]) / (i*m + 1)  # empirical CDF
    corr = itau_gaussian_corr(u)                        # Kendall's tau -> corr
    copula_sample = sample_gaussian_copula(corr, m, mu, sigma)
    for each dimension j:
        ranks = rank(copula_sample[:, j])
        mvppout[t, :, j] = emos_q[t, ranks, j]         # COBASE reorder
```

Window sizes tested: $i in {1, 2, 3, 5, 7, 10, 15, 20, 25, 30}$.

== Blended Copula (Blend)

The blend method constructs a dependence structure by combining two Gaussian copula correlation matrices --- one from past observations and one from recent ensemble forecasts --- into a single blended matrix. Two hyperparameters control this: the ensemble window size $i$ and the blend ratio $r$.

=== Blend the two matrices

Take a convex combination:

$ Sigma_"blend" = r dot Sigma_"hist" + (1 - r) dot Sigma_"ens", quad r in [0, 1] $ <eq-blend>

where $r = 1$ gives pure observation-based (equivalent to COBASE-GCA) and $r = 0$ gives pure ensemble-based correlation.

```
for each test day t:
    # Step 1: observation-based correlation (30-day window)
    z_obs = (obs[t-30:t] - mu_train) / sigma_train
    u_obs = norm.cdf(z_obs)
    Sigma_hist = itau_gaussian_corr(u_obs)          # Kendall tau -> corr

    # Step 2: ensemble-based correlation (i-day window)
    ens_pooled = ensfc[t-i+1 : t+1].reshape(-1, d)  # pool i*m rows
    u_ens = rank(ens_pooled) / (i*m + 1)             # empirical CDF
    Sigma_ens = itau_gaussian_corr(u_ens)

    # Step 3: blend
    Sigma = r * Sigma_hist + (1-r) * Sigma_ens
    if not pos_definite(Sigma): Sigma = nearest_pd(Sigma)

    # Step 4: sample and COBASE reorder
    copula_sample = sample_gaussian_copula(Sigma, m, mu, sigma)
    for each dimension j:
        ranks = rank(copula_sample[:, j])
        mvppout[t, :, j] = emos_q[t, ranks, j]
```

=== Grid search

A grid of 7 window sizes $times$ 7 blend ratios = 49 configurations is tested. The optimal is $i = 5, r = 0.8$ --- meaning 80% observation-based + 20% ensemble-based correlation, using a 5-day ensemble window. This makes intuitive sense: the observations provide the reliable backbone of the correlation structure, while a small dose of recent ensemble information adds flow-dependent adjustment.

= Scoring

All scores are negatively oriented (lower = better).

== CRPS

Univariate score per station per day. Identical across MVPP methods sharing the same EMOS marginals.

== Energy Score

$ "ES" = 1/m sum_(j=1)^m || bold(y) - bold(x)_j || - 1/(2m^2) sum_(j=1)^m sum_(k=1)^m || bold(x)_j - bold(x)_k || $ <eq-es>

== Variogram Score

$ "VS"_p = sum_(i < j) w_(i j) (|y_i - y_j|^p - 1/m sum_(k=1)^m |x_(i k) - x_(j k)|^p)^2 $ <eq-vs>

with $p = 0.5$ (default).

```
add_scores(score_env, result, method_name)
# Computes CRPS, ES, VS for each method and stores in score_env
```

= Diebold-Mariano Test

For loss series $e_1$ (model) and $e_2$ (benchmark):

$ d_t = |e_(1,t)| - |e_(2,t)| $ <eq-dm-diff>

$ "DM" = overline(d) / sqrt(hat(sigma)^2_d / n) $ <eq-dm>

where $hat(sigma)^2_d$ uses the Bartlett kernel. Under $H_0$: $"DM" tilde N(0, 1)$. 100 bootstrap resamples provide uncertainty.

```
benchmarks = config.dmcrps_bm + config.dmesvs_mvpp_bm + ...
compute_DM_scores(config, file_name, benchmarks)
# For each (model, benchmark) pair:
#   d = |score_model| - |score_benchmark|
#   DM = mean(d) / sqrt(bartlett_var(d) / n)
#   bootstrap: resample days 100x, recompute DM
```

= Visualization

```
create_all_plots(config)
# Loads score_env and dm_statistics from pickle files
# Generates DM boxplots, score tables, phase heatmaps
```

#figure(
  table(
    columns: (auto, auto),
    align: (left, left),
    stroke: 0.5pt,
    [*Plot*], [*Contents*],
    [`flos_dmcrps_t2m`], [CRPS DM: EMOS-Q vs EMOS-R per station],
    [`flos_dmesvs_mvpp`], [ES+VS: SSh, SimSSh, ECC, GCA vs COBASE-GCA],
    [`flos_dmesvs_parcop`], [ES+VS: each COBASE copula vs unshuffled],
    [`phase1_enswin_scores`], [Scores vs ensemble window size $i$],
    [`phase2_heatmap_es/vs`], [Heatmaps over $(i, r)$ grid],
    [`dm_blend_vs_*`], [DM comparisons for blend configs],
  ),
  caption: [Output figures],
)

= Results

== UVPP: EMOS-Q vs EMOS-R

#figure(
  image("Results/Figures/flos_dmcrps_t2m.png", width: 90%),
  caption: [DM test for CRPS: EMOS-Q vs EMOS-R per station. All three stations show DM $> 2$, confirming EMOS-Q (quantile-based) significantly outperforms EMOS-R (random draws) in univariate calibration.],
)

== Quantile vs Random Reordering

#figure(
  image("Results/Figures/flos_dmesvs_simssh.png", width: 90%),
  caption: [DM test: SimSchaake-Q vs SimSchaake-R. Quantile-based EMOS samples significantly improve both ES and VS over random samples, even after multivariate reordering.],
)

== COBASE Shuffle Improvement

#figure(
  image("Results/Figures/flos_dmesvs_parcop.png", width: 90%),
  caption: [DM test: each COBASE-shuffled copula vs its unshuffled version. All four copula families (GCA, Clayton, Frank, Gumbel) show significant improvement from COBASE shuffling on both ES and VS.],
)

== Standard MVPP Methods vs COBASE-GCA

#figure(
  image("Results/Figures/flos_dmesvs_mvpp.png", width: 90%),
  caption: [DM test: SSh, SimSSh, ECC, and unshuffled GCA vs COBASE-GCA-Q. Negative DM values indicate COBASE-GCA outperforms the benchmark on ES. On VS, the picture is more mixed.],
)

== Phase 1: Ensemble Window Optimization

#figure(
  image("Results/Figures/phase1_enswin_scores.png", width: 100%),
  caption: [Phase 1 scores vs ensemble window size $i$. EnsWin uses the COBASE approach (fit copula on ensemble $arrow$ sample $arrow$ rank $arrow$ reorder EMOS-Q). Small windows ($i = 1$--$3$) are competitive with COBASE-GCA-Q but larger windows degrade.],
)

== Phase 2: Blend Heatmaps

#figure(
  image("Results/Figures/phase2_heatmap_es.png", width: 85%),
  caption: [Energy Score heatmap over the $(i, r)$ grid. The blue-outlined cell marks the optimal configuration. Higher $r$ (more observation weight) consistently improves ES. The best blend beats both COBASE-GCA-Q and ECC-Q reference scores.],
)

#figure(
  image("Results/Figures/phase2_heatmap_vs.png", width: 85%),
  caption: [Variogram Score heatmap. The VS optimum may differ from the ES optimum. Pure ensemble ($r = 0$) degrades sharply for larger windows. High $r$ values are needed for competitive VS.],
)

== Phase 2: Blend Lines

#figure(
  image("Results/Figures/phase2_blend_lines.png", width: 100%),
  caption: [ES and VS vs blend ratio $r$, one line per window size. All blend lines converge toward high $r$. Larger windows need more observation weight to recover. The raw ensemble (grey dotted) is a lower bound that post-processing methods cannot reach.],
)

== DM Tests: Blend vs Benchmarks

#figure(
  image("Results/Figures/dm_blend_vs_ecc_q.png", width: 100%),
)

#figure(
  image("Results/Figures/dm_blend_vs_cobase_copgca_q.png", width: 100%),
)

#figure(
  image("Results/Figures/dm_blend_vs_all_cobase.png", width: 100%),
)



== DM Comparisons

=== Blend vs All COBASE Methods

#figure(
  image("Results/Figures/dm_blend_vs_all_cobase_methods.png", width: 100%),
)

=== Blend vs All Standard Methods

#figure(
  image("Results/Figures/dm_blend_vs_all_standard.png", width: 100%),
)

=== EnsWin vs COBASE and Key Benchmarks

#figure(
  image("Results/Figures/dm_enswin_vs_cobase.png", width: 100%),
)

=== Blend vs EnsWin vs COBASE-GCA vs ECC

#figure(
  image("Results/Figures/dm_head_to_head.png", width: 100%),
)

=== Blended ($r = 0.8$) vs Pure ($r = 1.0$)

#figure(
  image("Results/Figures/dm_blend_vs_pure.png", width: 100%),
)
