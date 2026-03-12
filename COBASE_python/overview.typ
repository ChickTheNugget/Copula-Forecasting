#set page(margin: 2cm)
#set text(font: "New Computer Modern", size: 11pt)
#set heading(numbering: "1.1")
#set par(justify: true)
#set math.equation(numbering: "(1)")

#align(center)[
  #text(size: 20pt, weight: "bold")[COBASE Overview]
  #v(0.5em)
  #text(size: 12pt)[Copula-Based Ensemble Post-Processing]
  #v(0.3em)
  #text(size: 10pt, style: "italic")[Technical Documentation]
]

#v(1em)

#outline(indent: 1.5em, depth: 3)

#pagebreak()

= R vs Python Validation

=== Energy Score Comparison

#table(
  columns: (1fr, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  [*Method*], [*R mean*], [*Py mean*], [*% Error*], [*Corr*],
  [ens], [1.5686], [1.5686], [0.000%], [1.000],
  [ECC-Q], [1.5916], [1.5874], [0.265%], [0.998],
  [EMOS-Q], [1.6454], [1.6405], [0.298%], [0.998],
  [SimSchaake-Q], [1.5924], [1.5881], [0.270%], [0.998],
  [SSh-I14-Q], [1.6116], [1.6044], [0.445%], [0.997],
  [COBASE-CopGCA-Q], [1.5940], [1.5835], [0.658%], [0.996],
  [COBASE-Clayton-Q], [1.5928], [1.5818], [0.690%], [0.996],
  [COBASE-Gumbel-Q], [1.5903], [1.5878], [0.159%], [0.996],
  [COBASE-Frank-Q], [1.5906], [1.5881], [0.153%], [0.996],
  [CopGCA], [1.6623], [1.6585], [0.229%], [0.876],
  [Clayton], [1.6743], [1.6558], [1.102%], [0.912],
  [Gumbel], [1.6572], [1.6551], [0.128%], [0.920],
  [*Frank*], [*1.6342*], [*1.7148*], [*4.934%*], [*0.839*],
  [ECC-R], [1.6872], [1.6667], [1.217%], [0.919],
  [EMOS-R], [1.6891], [1.6687], [1.209%], [0.914],
  [SimSchaake-R], [1.6863], [1.6634], [1.358%], [0.917],
)

=== Variogram Score (p=0.5) Comparison

#table(
  columns: (1fr, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  [*Method*], [*R mean*], [*Py mean*], [*% Error*], [*Corr*],
  [ens], [1.6040], [1.6040], [0.000%], [1.000],
  [ECC-Q], [1.5799], [1.5732], [0.425%], [0.997],
  [EMOS-Q], [2.0203], [1.9829], [1.855%], [0.992],
  [SimSchaake-Q], [1.6139], [1.6046], [0.581%], [0.997],
  [SSh-I14-Q], [1.7488], [1.7281], [1.184%], [0.975],
  [COBASE-CopGCA-Q], [1.6085], [1.6051], [0.212%], [0.957],
  [COBASE-Clayton-Q], [1.6030], [1.6002], [0.177%], [0.967],
  [COBASE-Gumbel-Q], [1.6227], [1.5944], [1.745%], [0.965],
  [COBASE-Frank-Q], [1.6016], [1.5732], [1.772%], [0.950],
  [CopGCA], [1.7127], [1.7368], [1.404%], [0.851],
  [*Clayton*], [*1.7165*], [*1.6678*], [*2.838%*], [*0.871*],
  [*Gumbel*], [*1.6301*], [*1.7411*], [*6.814%*], [*0.891*],
  [*Frank*], [*1.6852*], [*1.7364*], [*3.042%*], [*0.819*],
  [*ECC-R*], [*1.8257*], [*1.7482*], [*4.246%*], [*0.847*],
  [*EMOS-R*], [*1.8372*], [*1.7902*], [*2.562%*], [*0.856*],
  [*SimSchaake-R*], [*1.8476*], [*1.7603*], [*4.729%*], [*0.854*],
)

=== CRPS Comparison

#table(
  columns: (1fr, auto, auto, auto, auto),
  align: (left, right, right, right, right),
  [*Method*], [*R mean*], [*Py mean*], [*% Error*], [*Corr*],
  [ens], [0.7885], [0.7885], [0.000%], [1.000],
  [ECC-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [EMOS-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [SimSchaake-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [SSh-I14-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [COBASE-CopGCA-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [COBASE-Clayton-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [COBASE-Gumbel-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [COBASE-Frank-Q], [0.7799], [0.7786], [0.161%], [0.997],
  [CopGCA], [0.8343], [0.8324], [0.229%], [0.869],
  [Clayton], [0.8436], [0.8339], [1.149%], [0.904],
  [Gumbel], [0.8323], [0.8234], [1.075%], [0.903],
  [*Frank*], [*0.8181*], [*0.8642*], [*5.640%*], [*0.834*],
  [ECC-R], [0.8453], [0.8381], [0.855%], [0.903],
  [EMOS-R], [0.8453], [0.8381], [0.855%], [0.903],
  [SimSchaake-R], [0.8453], [0.8381], [0.855%], [0.903],
)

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

Fits a plain $d$-dimensional Archimedean copula with a single parameter $theta$.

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

=== Blend the two matrices
- $tau_"hist"$: from the 30-day observation window 
- $tau_"ens"$: from $i$ days of raw ensemble members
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
)

== Quantile vs Random Reordering

#figure(
  image("Results/Figures/flos_dmesvs_simssh.png", width: 90%),
  caption: [DM test: SimSchaake-Q vs SimSchaake-R. Quantile-based EMOS samples significantly improve both ES and VS over random samples, even after multivariate reordering.],
)

== COBASE Shuffle Improvement

#figure(
  image("Results/Figures/flos_dmesvs_parcop.png", width: 90%),
)

== Standard MVPP Methods vs COBASE-GCA

#figure(
  image("Results/Figures/flos_dmesvs_mvpp.png", width: 90%),
)

== Ensemble Window Optimization

#figure(
  image("Results/Figures/phase1_enswin_scores.png", width: 100%),
)

== Blend Heatmaps

#figure(
  image("Results/Figures/phase2_heatmap_es.png", width: 85%),
)

#figure(
  image("Results/Figures/phase2_heatmap_vs.png", width: 85%),
)

== Blend Lines

#figure(
  image("Results/Figures/phase2_blend_lines.png", width: 100%),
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

== Blended Archimedean Copulas (BlendClayton, BlendFrank, BlendGumbel)


- $tau_"hist"$: from the 30-day observation window 
- $tau_"ens"$: from $i$ days of raw ensemble members

Then blend:

$ tau_"blend" = r dot tau_"hist" + (1 - r) dot tau_"ens", quad r in [0, 1] $ <eq-blend-arch>


Sampling then proceeds identically to the standard Archimedean methods, followed by the COBASE reorder against EMOS-Q.

```
for each test day t:
    # Step 1: observation-based tau (30-day window)
    z_obs = (obs[t-30:t] - mu_train) / sigma_train
    u_obs = norm.cdf(z_obs)
    tau_hist = mean of all pairwise kendalltau(u_obs)

    # Step 2: ensemble-based tau (i-day window)
    ens_pooled = ensfc[t-i+1 : t+1].reshape(-1, d)
    u_ens = rank(ens_pooled) / (i*m + 1)
    tau_ens = mean of all pairwise kendalltau(u_ens)

    # Step 3: blend and convert
    tau_blend = r * tau_hist + (1-r) * tau_ens
    theta = invert_tau_theta(tau_blend, method)

    # Step 4: sample and COBASE reorder
    u_sample = sample_archimedean(method, theta, d, m)
    copula_sample = norm.ppf(u_sample, mu, sigma)
    for each dimension j:
        ranks = rank(copula_sample[:, j])
        mvppout[t, :, j] = emos_q[t, ranks, j]
```

=== Grid search

The same grid of 7 window sizes $times$ 7 blend ratios = 49 configurations is tested for each of the three Archimedean families, giving $3 times 49 = 147$ additional configurations.

=== Blend-Clayton Heatmaps

#figure(
  image("Results/Figures/phase3_heatmap_es_blendclayton.png", width: 85%),
)

#figure(
  image("Results/Figures/phase3_heatmap_vs_blendclayton.png", width: 85%),
)

=== Blend-Frank Heatmaps

#figure(
  image("Results/Figures/phase3_heatmap_es_blendfrank.png", width: 85%),
)

#figure(
  image("Results/Figures/phase3_heatmap_vs_blendfrank.png", width: 85%),
)

=== Blend-Gumbel Heatmaps

#figure(
  image("Results/Figures/phase3_heatmap_es_blendgumbel.png", width: 85%),
)

#figure(
  image("Results/Figures/phase3_heatmap_vs_blendgumbel.png", width: 85%),
)

=== Blend-Archimedean Lines

#figure(
  image("Results/Figures/phase3_blend_lines_blendclayton.png", width: 100%),
)

#figure(
  image("Results/Figures/phase3_blend_lines_blendfrank.png", width: 100%),
)

#figure(
  image("Results/Figures/phase3_blend_lines_blendgumbel.png", width: 100%),
)

=== DM Tests: BlendFrank vs COBASE and Blend Methods

#figure(
  image("Results/Figures/dm_blendfrank_vs_cobase.png", width: 100%),
)

== Balanced Blend

- $tau_"hist"$: from the i-day observation window 
- $tau_"ens"$: from $i$ days of raw ensemble members

For the Gaussian case:

$ Sigma_"blend" = r dot hat(Sigma)_"obs"^((i)) + (1-r) dot hat(Sigma)_"ens"^((i)) $

For the Archimedean case:

$ tau_"blend" = r dot hat(tau)_"obs"^((i)) + (1-r) dot hat(tau)_"ens"^((i)) $

The same grid of 7 window sizes $times$ 7 blend ratios = 49 configurations is tested for each of the four copula families (Gaussian, Clayton, Frank, Gumbel), giving $4 times 49 = 196$ configurations.

=== Balanced Blend Lines

#figure(
  image("Results/Figures/phase4_blend_lines_blendbalanced.png", width: 100%),
)

#figure(
  image("Results/Figures/phase4_blend_lines_blendbalancedclayton.png", width: 100%),
)

#figure(
  image("Results/Figures/phase4_blend_lines_blendbalancedfrank.png", width: 100%),
)

#figure(
  image("Results/Figures/phase4_blend_lines_blendbalancedgumbel.png", width: 100%),
)

=== DM Tests: BlendBalancedFrank vs COBASE and Blend Methods

#figure(
  image("Results/Figures/dm_balanced_vs_cobase.png", width: 100%),
)

== Conclusion

=== Summary of key methods

#table(
  columns: (1fr, auto, auto),
  align: (left, right, right),
  [*Method*], [*ES*], [*VS*],
  [Raw ensemble], [1.5686], [1.6040],
  [ECC-Q], [1.5874], [1.5732],
  [SimSchaake-Q], [1.5881], [1.6046],
  [SSh-I14-Q], [1.6044], [1.7281],
  [COBASE-CopGCA-Q], [1.5835], [1.6051],
  [COBASE-Clayton-Q], [1.5818], [1.6002],
  [COBASE-Frank-Q], [1.5881], [1.5732],
  [COBASE-Gumbel-Q], [1.5878], [1.5944],
  [EnsWin-i7 (best EnsWin)], [1.5858], [1.6583],
  [Blend-i5\_r80 (best Gaussian)], [1.5806], [1.6015],
  [BlendClayton-i5\_r50], [1.5812], [1.5957],
  [*BlendFrank-i10\_r60*], [*1.5802*], [*1.5604*],
  [BlendGumbel-i30\_r80], [1.5854], [1.6034],
  [BlendBalanced-i10\_r50], [1.5814], [1.6179],
  [BlendBalancedClayton-i30\_r100], [1.5854], [1.6262],
  [*BlendBalancedFrank-i15\_r60*], [*1.5809*], [*1.5426*],
  [BlendBalancedGumbel-i30\_r80], [1.5854], [1.6034],
  [EMOS-Q], [1.6405], [1.9829],
)
