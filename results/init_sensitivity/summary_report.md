# NSFA Initialization Sensitivity Report (`IBP prior` vs `SVD K0=30`)

## Demo 1 (Overlapping blocks, homoscedastic, n=100, p=1956, r=5)

- **Schedule**: `n_iter=20000`, `burn_in=10000`, `thin=10`, `max_factors=80`

| Initialization | K0 | First Hit r=5 | K Mean (95% CI) | P(K=5) | RelFro (MC) | RelFro (Plug-in) | Noise MAE | Min Subspace Cos | FDR / FNDR | Cov ESS (med) | Sampling (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **IBP prior** | 6 | 220 | 5.88 (5, 8) | 0.42 | 0.2122 | 0.2140 | 0.1110 | 0.9854 | 0.0932 / 0.0000 | 914.8 | 843.6 |
| **SVD K0=30** | 30 | 630 | 5.75 (5, 8) | 0.50 | 0.2235 | 0.2256 | 0.1132 | 0.9796 | 0.2246 / 0.0000 | 878.7 | 1221.9 |

- **Cross-initialization split-Rhat (2 chains)**: `K = 1.0122`, `alpha = 1.0030`, `mean(sigma2) = 0.9999`, `probe Sigma_ij median = 1.0662` (`max = 1.4839`)

## Demo 2 (Random sparse, heteroscedastic, n=100, p=1000, r=5)

- **Schedule**: `n_iter=20000`, `burn_in=10000`, `thin=10`, `max_factors=80`

| Initialization | K0 | First Hit r=5 | K Mean (95% CI) | P(K=5) | RelFro (MC) | RelFro (Plug-in) | Noise MAE | Min Subspace Cos | FDR / FNDR | Cov ESS (med) | Sampling (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **IBP prior** | 6 | 4228 | 5.34 (5, 7) | 0.72 | 0.1869 | 0.1841 | 0.0672 | 0.9945 | 0.0414 / 0.0001 | 888.4 | 378.4 |
| **SVD K0=30** | 30 | 104 | 5.36 (5, 7) | 0.70 | 0.4267 | 0.4243 | 0.0681 | 0.9895 | 0.3979 / 0.0370 | 47.7 | 395.2 |

- **Cross-initialization split-Rhat (2 chains)**: `K = 0.9999`, `alpha = 1.0011`, `mean(sigma2) = 1.0417`, `probe Sigma_ij median = 1.2678` (`max = 2.0238`)

### DEMO1 Figures

![demo1 initial loadings](demo1_initial_loadings.png)

![demo1 K trajectory](demo1_k_trajectory.png)

![demo1 metrics comparison](demo1_metrics_comparison.png)

![demo1 covariance heatmaps](demo1_covariance_heatmaps.png)

### DEMO2 Figures

![demo2 initial loadings](demo2_initial_loadings.png)

![demo2 K trajectory](demo2_k_trajectory.png)

![demo2 metrics comparison](demo2_metrics_comparison.png)

![demo2 covariance heatmaps](demo2_covariance_heatmaps.png)

