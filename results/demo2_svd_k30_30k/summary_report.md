# NSFA Initialization Sensitivity Report (`IBP prior` vs `SVD K0=30`)

## Demo 2 (Random sparse, heteroscedastic, n=100, p=1000, r=5)

- **Schedule**: `n_iter=30000`, `burn_in=20000`, `thin=10`, `max_factors=80`

| Initialization | K0 | First Hit r=5 | K Mean (95% CI) | P(K=5) | RelFro (MC) | RelFro (Plug-in) | Noise MAE | Min Subspace Cos | FDR / FNDR | Cov ESS (med) | Sampling (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SVD K0=30** | 30 | 104 | 5.35 (5, 7) | 0.71 | 0.4307 | 0.4287 | 0.0679 | 0.9895 | 0.4011 / 0.0373 | 90.0 | 605.8 |

### DEMO2 Figures

![demo2 initial loadings](demo2_initial_loadings.png)

![demo2 K trajectory](demo2_k_trajectory.png)

![demo2 metrics comparison](demo2_metrics_comparison.png)

![demo2 covariance heatmaps](demo2_covariance_heatmaps.png)

![demo2 posterior loadings](demo2_posterior_loadings.png)

