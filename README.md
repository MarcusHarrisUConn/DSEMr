# DSEMr <a href="https://marcusharrisphd.com/DSEMr/"><img src="man/figures/logo.png" align="right" height="139" alt="DSEMr hex logo" /></a>

<!-- badges: start -->
[![R-CMD-check](https://github.com/MarcusHarrisUConn/DSEMr/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/MarcusHarrisUConn/DSEMr/actions/workflows/R-CMD-check.yaml)
[![pkgdown](https://github.com/MarcusHarrisUConn/DSEMr/actions/workflows/pkgdown.yaml/badge.svg)](https://marcusharrisphd.com/DSEMr/)
[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3+-264653.svg)](https://marcusharrisphd.com/DSEMr/LICENSE.html)
<!-- badges: end -->

`DSEMr` is an open-source R package for Bayesian Dynamic Structural Equation Modeling (DSEM) with intensive longitudinal and time-series data. It supports both extended `lavaan` formulas and section-based SEM scripts, estimates models using an offline-vendored Rust numerical engine (`extendr`) alongside a transparent R reference implementation, and includes an interactive Shiny studio (`run_dsemr()`).

- **Documentation & Tutorials:** <https://marcusharrisphd.com/DSEMr/>
- **Reference Manual (PDF):** <https://marcusharrisphd.com/DSEMr/DSEMr-manual.pdf>
- **Mathematical Specification (PDF):** <https://marcusharrisphd.com/DSEMr/DSEMr-Mathematical-Specification.pdf>
- **Validation & Benchmark Report (PDF):** <https://marcusharrisphd.com/DSEMr/DSEMr-Validation-Benchmark-Report.pdf>

## Where to Start

| What you want to do | Starting point |
|---|---|
| Fit your first AR(1) or two-level EMA model | [Getting started](https://marcusharrisphd.com/DSEMr/articles/getting-started.html) |
| Walk through a full EMA analysis from raw data to APA tables | [Applied EMA tutorial](https://marcusharrisphd.com/DSEMr/articles/ema-walkthrough.html) |
| Model random slopes, innovation variance (`logv`), and between-person predictors | [Two-level location-scale DSEM](https://marcusharrisphd.com/DSEMr/articles/two-level-dsem.html) |
| Analyze moments nested in days nested in people, or crossed subject-by-time data | [Three-level and cross-classified DSEM](https://marcusharrisphd.com/DSEMr/articles/three-level-dsem.html) |
| Analyze irregular timestamps directly or use the graphical interface | [Continuous-time DSEM and Shiny studio](https://marcusharrisphd.com/DSEMr/articles/continuous-time-and-studio.html) |

## Installation

`DSEMr` compiles offline using vendored Rust crates (`src/rust/vendor.tar.xz`). Building from source requires R >= 4.2.0 and a Rust toolchain (`rustc` and `cargo` >= 1.71.0).

```r
# install.packages("DSEMr") # once on CRAN
# Development version:
remotes::install_github("MarcusHarrisUConn/DSEMr")
```

## Quick Example

Below is a minimal two-level location-scale DSEM for intensive longitudinal data. Each person has their own mean (`y`), autoregressive carry-over slope (`s`), and log residual variance (`logv`), all allowed to covary at the between-person level.

```r
library(DSEMr)

dat <- simulate_dsem(
  n = 25, clusters = 15, intercept = 0.5, ar = 0.45, sigma = 0.7,
  random_sd = c(0.3, 0.08, 0.15), id = "subject", time = "time", seed = 42
)

model <- dsem_model("
  level: 1
    s | y ~ lag(y, 1)
    logv | y ~~ y
  level: 2
    y ~~ s + logv
    s ~~ logv
", id = "subject", time = "time")

fit <- dsem(model, dat, chains = 2, iter = 600, warmup = 300, seed = 42)
summary(fit, standardized = TRUE)
dsem_table(fit, format = "markdown")
```

To build models interactively with live SVG path diagrams, rendered LaTeX equations, MCMC trace plots, and Quarto report downloads, launch the built-in Shiny studio:

```r
DSEMr::run_dsemr()
```

## Supported Model Families

| Model family | Methodological foundation | Status |
|---|---|---|
| Single-level AR(p), VAR(p), sparse lags, and lagged covariates | Shumway & Stoffer (2011) | Validated |
| Single-level Dynamic CFA (DAFS and WNFS) | Molenaar (1985); Zhang & Nesselroade (2007) | Validated |
| Binary and ordinal probit DSEM, and dynamic IRT | Albert & Chib (1993); Asparouhov et al. (2018) | Validated |
| Single-level and two-level Tobit censored DSEM | Bayesian Tobit data augmentation | Validated |
| Two-level location-scale DSEM (latent centering, random slopes, `logv`, distal outcomes, short-T stationary MH) | Asparouhov et al. (2018); McNeish & Hamaker (2020); Asparouhov (2026) | Validated |
| Two-level multivariate VAR with correlated innovations ($\Sigma_W$) and random residual covariances (`logvf`) | Schuurman et al. (2016); Asparouhov et al. (2018) | Validated |
| Two-level measurement-error models, exact collapsed ARMA(1,1), dynamic CFA, and multi-factor SEM | Asparouhov, Hamaker, & Muthén (2018) | Validated |
| Residual DSEM (`RDSEM`) across 1, 2, and 3 levels | Asparouhov & Muthén (2020) | Validated |
| Cross-classified DSEM, `DEFINE` transforms, and dynamic CFA with random factor loadings | Asparouhov, Hamaker, & Muthén (2018) | Validated |
| Three-level DSEM (`DSEM3`) with simultaneous block Gibbs, Level-2 AR(1), and PSEM shrinkage priors | Asparouhov & Muthén (2026) | Validated |
| Continuous-time DSEM (`dsem_ct()`, Ornstein-Uhlenbeck drift/diffusion and continuous-time IRFs) | Oud & Jansen (2000); Asparouhov & Muthén (2025) | Validated |

## Main Functions

- **Model specification:** `dsem_model()`, `dsem_spec()`, `as_dsem_model()`, `mplus_to_dsem()`, `dsem_tinterval()`
- **Estimation and interactive studio:** `dsem()`, `dsem_ct()`, `run_dsemr()`
- **Post-estimation analytics:** `dsem_standardize()`, `dsem_r2()`, `dsem_partial_cor()`, `dsem_hypothesis()`, `dsem_irf()`, `dsem_fscomparison()`, `dsem_vif()`
- **Model comparison and inspection:** `dsem_dic()`, `dsem_compare()`, `anova()`, `dsem_inspect()`
- **Reporting and reproducible export:** `dsem_table()`, `dsem_equations()`, `dsem_diagram()`, `dsem_code()`, `dsem_to_lavaan()`, `dsem_to_mplus()`
- **Simulation and parallel compute:** `simulate_dsem()`, `dsem_monte_carlo()`, `dsem_compute()`
- **Standard R S3 methods:** `summary()`, `coef()`, `vcov()`, `confint()`, `logLik()`, `fitted()`, `residuals()`, `predict()`, `plot()`

## License

`DSEMr` is an independent open-source implementation of published Dynamic Structural Equation Modeling methods, licensed under GPL (>= 3).
