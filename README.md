<div align="center">

# Physics-Constrained Neural Networks for Solar Power Forecasting with Uncertainty Quantification

**Adaptive Residual PCNN · Cross-Domain Multi-Task Learning · Conformal Uncertainty Calibration**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Audit](https://img.shields.io/badge/Metric%20Audit-178%2F178%20PASS-brightgreen)](Documentation/phase8_audit.md)
[![Phases](https://img.shields.io/badge/Phases-1--9%20Complete-blue)](Documentation/)
[![License](https://img.shields.io/badge/License-Research-lightgrey)](LICENSE)

</div>

---

## Abstract

Solar photovoltaic power output depends on rapidly varying atmospheric conditions, making accurate forecasting a central challenge for grid integration. Pure data-driven neural networks risk physically implausible predictions and fail when trained weather data and power labels originate from different measurement systems. This repository reproduces and substantially extends a Physics-Constrained Neural Network (PCNN) for solar PV forecasting through nine research phases. The principal contributions are: (1) an **Adaptive Residual PCNN (AR-PCNN)** that learns a dynamic gate α and a residual correction on top of an analytical physics prior; (2) **cross-domain multi-task learning** that lifts Renewables.ninja transfer R² from ≈ 0.49 to **0.86** (val-holdout **0.81**); (3) **conformal post-hoc uncertainty calibration** achieving PICP = 0.944 against a 0.95 target; and (4) an **independent metric audit** in which all 178 checks pass against saved prediction arrays. Five-seed robustness at λ_ext = 1.0 yields Ninja R² = **0.877 ± 0.014**. The codebase is structured for full reproducibility: every headline number traces directly to a JSON or NPZ artifact, never to prose alone.

**Keywords:** solar power forecasting · physics-constrained neural network · adaptive gate · residual learning · cross-domain transfer · multi-task learning · conformal prediction · uncertainty quantification · NSRDB · Renewables.ninja

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Literature Context and Research Gap](#2-literature-context-and-research-gap)
3. [Research Objectives and Contributions](#3-research-objectives-and-contributions)
4. [Dataset Description](#4-dataset-description)
5. [Exploratory Data Analysis](#5-exploratory-data-analysis)
6. [Data Preprocessing Pipeline](#6-data-preprocessing-pipeline)
7. [Proposed Methodology](#7-proposed-methodology)
8. [System and Model Architecture](#8-system-and-model-architecture)
9. [Mathematical Formulation](#9-mathematical-formulation)
10. [Training and Optimization](#10-training-and-optimization)
11. [Uncertainty Quantification](#11-uncertainty-quantification)
12. [Experimental Setup](#12-experimental-setup)
13. [Evaluation Metrics](#13-evaluation-metrics)
14. [Results and Discussion](#14-results-and-discussion)
15. [Comparative Analysis](#15-comparative-analysis)
16. [Ablation Study](#16-ablation-study)
17. [Phase 9 Evidence Pack](#17-phase-9-evidence-pack)
18. [Limitations and Important Caveats](#18-limitations-and-important-caveats)
19. [Future Work](#19-future-work)
20. [Conclusion](#20-conclusion)
21. [Repository Structure](#21-repository-structure)
22. [Installation and Execution](#22-installation-and-execution)
23. [Reproducibility](#23-reproducibility)
24. [References](#24-references)

---

## 1. Introduction

The global transition to renewable energy requires reliable and accurate solar power forecasting. Photovoltaic (PV) generation depends nonlinearly on irradiance, temperature, humidity, and solar geometry — a high-dimensional relationship that varies seasonally, diurnally, and with local atmospheric conditions. While deep neural networks are capable universal function approximators, their black-box nature creates three practical problems in this domain:

**Physical plausibility.** An unconstrained network can predict negative power output or values exceeding panel rated capacity, both physically impossible outcomes that damage downstream grid planning.

**Domain shift.** Weather data acquired from one measurement network (e.g., NSRDB satellite-derived irradiance) may pair poorly with power labels from a different system (e.g., Renewables.ninja simulation), creating a distributional mismatch that degrades transfer performance.

**Uncertainty quantification.** A single point forecast does not communicate the model's confidence. Grid operators need calibrated prediction intervals that contain the true value at a specified probability, not merely narrow or arbitrarily wide bands.

This repository addresses all three problems within a unified framework. It first reproduces the dual-branch PCNN from the reference paper (Results in Engineering, 2026), diagnoses its failure modes, then develops the AR-PCNN and cross-domain multi-task architecture across nine progressive phases.

---

## 2. Literature Context and Research Gap

**Physics-informed machine learning** has emerged as a principled alternative to purely data-driven models. Early work in PV forecasting relied on physical models such as the Perez irradiance decomposition and the one-diode cell model. Statistical methods (ARIMA, support vector regression) improved short-term forecasting but cannot capture non-stationary weather regimes. Deep learning — particularly LSTM and CNN architectures — achieved state-of-the-art accuracy but ignored known physics.

Recent hybrid approaches constrain neural networks with physical equations through penalty terms (soft constraints) or hard architectural clamps (hard constraints). The reference paper (Solar, 2026) proposes a dual-branch PCNN that concatenates a scaled physics prior into the neural network fusion layer, enforcing capacity and non-negativity penalties during training.

**Identified research gaps** that this repository addresses:

| Gap | This Work |
|-----|-----------|
| Fixed physics weighting — the network cannot decide how much to trust the analytical prior | Adaptive gate α ∈ (0,1) learnt end-to-end |
| No mechanism to correct residual errors missed by the physics prior | Learned residual head r |
| Over-wide or under-covered uncertainty bands (PICP ≈ 1.0 for PCNN) | Conformal scaling on validation holdout |
| Poor cross-domain transfer to different PV system labels | Masked multi-task external head |
| No independent metric verification from raw arrays | Phase 8 audit: 178/178 checks |

---

## 3. Research Objectives and Contributions

**Primary objective:** develop a solar power forecasting model that respects physical constraints, transfers across measurement domains, and reports calibrated uncertainty.

**Specific contributions:**

1. **AR-PCNN** — an adaptive residual architecture where ŷ = clamp(α · P_physics + r), with α and r both learned from the shared encoder.
2. **Cross-domain multi-task learning** — a masked external head on the same encoder that maps to Renewables.ninja kW labels, lifting Ninja R² from 0.49 → 0.86.
3. **Conformal uncertainty calibration** — post-hoc std-scaling of MC Dropout intervals on a validation calibration set, achieving PICP ≈ 0.944 (target 0.95).
4. **Nine-phase experimental protocol** — systematic ablation, λ-sensitivity sweep, 5-seed stability, gate interpretability, PCA embeddings, regime analysis, and noise robustness.
5. **178/178 independent audit** — every reported metric independently recalculated from saved prediction arrays, with no tolerance for discrepancies beyond numerical precision.

---

## 4. Dataset Description

### 4.1 Primary Dataset — NSRDB

The National Solar Radiation Database (NSRDB) provides hourly satellite-derived irradiance and meteorological records for South India.

| Attribute | Value |
|-----------|-------|
| Source | NSRDB Physical Solar Model v3 |
| Location | 13.06°N, 80.25°E (Chennai region) |
| Period | 2016-01-01 to 2020-12-31 |
| Temporal resolution | Hourly |
| Total records | 43,848 |
| Missing values | **0** (zero across all features) |
| Target variable | Physics-derived panel power (W), TS250 panel |
| Rated capacity | 250 W |

**Site note:** The NSRDB query point (13.06°N, 80.25°E) is approximately 25 km from the VITCC campus (12.84°N, 80.15°E) used in the reference paper. This offset is disclosed; numerical results are not cross-compared with the published paper's absolute MAE values.

### 4.2 External Dataset — Renewables.ninja

| Attribute | Value |
|-----------|-------|
| Source | Renewables.ninja PV simulation v1.1 |
| Location | Same Chennai region |
| Period | 2019-01-01 to 2019-12-31 |
| System | 10 kW (40 × TS250 panels) |
| Records | 8,760 hourly |
| Role | External cross-domain labels for multi-task training only |

### 4.3 Input Features

The model receives 14 normalized features:

| # | Feature | Units | Physical Role |
|---|---------|-------|---------------|
| 1 | GHI | W/m² | Global horizontal irradiance — primary power driver |
| 2 | DNI | W/m² | Direct normal irradiance |
| 3 | DHI | W/m² | Diffuse horizontal irradiance |
| 4 | Temperature | °C | Cell temperature coefficient |
| 5 | Relative Humidity | % | Atmospheric transmittance |
| 6 | Pressure | hPa | Air mass |
| 7 | Surface Albedo | — | Ground reflectance |
| 8 | Wind Speed | m/s | Convective panel cooling |
| 9 | Wind Direction | ° | Directional cooling |
| 10 | Dew Point | °C | Moisture proxy |
| 11 | Precipitable Water | cm | Atmospheric absorption |
| 12 | Solar Zenith Angle | ° | Geometric irradiance scaling |
| 13 | hour_sin | — | Cyclic time encoding |
| 14 | hour_cos | — | Cyclic time encoding |

### 4.4 Chronological Split

| Split | Period | Samples | Purpose |
|-------|--------|---------|---------|
| Train | Jan 2016 – Mar 2019 | 28,062 | Model training + scaler fitting |
| Validation | Mar 2019 – Jan 2020 | 7,016 | Hyperparameter selection + UQ calibration |
| Test | Jan 2020 – Dec 2020 | 8,770 | Final evaluation (zero Ninja labels) |

The split is strictly chronological. No timestamp overlap exists between any two splits (verified by Phase 7/8 audit). The Z-score scaler is fitted on training data only.


---

## 5. Exploratory Data Analysis

### 5.1 Dataset Overview and Target Distribution

The NSRDB dataset spans five full years (2016–2020) with no missing values in any feature column. GHI exhibits a clear annual cycle, peaking in pre-monsoon months (March–May) and dipping during the monsoon season (June–September). The physics-derived target power (bounded at P_rated = 250 W) mirrors this irradiance seasonality.

![Figure 1](docs/figures/fig01_dataset_overview.png)

**Figure 1. NSRDB Dataset Overview.**
*(a) Monthly-mean GHI across 2016–2020, illustrating the annual irradiance cycle and monsoon-driven dip. (b) Distribution of physics-derived target power for all 43,848 hourly samples; the strong left-skew reflects the dominance of night-time zero-generation hours.*

### 5.2 Feature Correlation Structure

Strong positive correlations exist among the irradiance components (GHI–DNI: r = 0.89, GHI–DHI: r = 0.86). Relative Humidity shows a substantial negative correlation with GHI (r = −0.77), reflecting the cloud-cover relationship. Solar Zenith Angle correlates negatively with GHI, as expected geometrically. Temperature and dew point are tightly coupled (r ≈ 0.90), suggesting partial redundancy between these thermal features.

![Figure 2](docs/figures/fig02_correlation_heatmap.png)

**Figure 2. Feature Correlation Matrix — Training Split (28,062 samples).**
*Lower-triangle Pearson correlation heatmap. Strong irradiance co-correlations and the GHI–RH anti-correlation are physically interpretable. Colour scale: blue = negative, red = positive.*

![Figure 38](docs/figures/fig38_correlation_heatmap_eda.png)

**Figure 38. Feature Correlation Heatmap — Phase 2 EDA (Original).**
*The original Phase 2 correlation heatmap generated directly from the NSRDB pipeline, showing all 14 input features including engineered time encodings.*

### 5.3 Feature Distributions

The six most physically informative input variables show distinct distribution shapes that motivate normalization before neural network training.

![Figure 3](docs/figures/fig03_feature_distributions.png)

**Figure 3. Distribution of Key Input Features — Training Split.**
*Each panel shows a histogram overlaid with a kernel density estimate. GHI and DNI are strongly right-skewed due to night-time zero values. Temperature follows a near-Gaussian seasonal distribution. Solar Zenith Angle shows a bimodal structure reflecting the daily sunrise–sunset geometry.*

### 5.4 Diurnal and Seasonal Irradiance Profiles

GHI peaks between 10:00 and 14:00 IST across all seasons. Summer months produce the highest irradiance, while monsoon months (June–August) show significant suppression relative to clear-sky values. Monthly-mean target power peaks in March–April at approximately 80 W (mean across all hours including night).

![Figure 4](docs/figures/fig04_diurnal_seasonal.png)

**Figure 4. Temporal Irradiance and Power Profiles.**
*(a) Diurnal GHI profile by season, averaged over 2016–2020. Summer produces the highest peak irradiance; monsoon months show persistent suppression. (b) Monthly-mean physics-derived target power, following the annual irradiance cycle.*

The EDA pipeline also generates standalone reference visualizations of the target power distribution and the original correlation map, preserved from Phase 2:

![Figure 39](docs/figures/fig39_target_distribution_eda.png)

**Figure 39. Target Power Distribution — Phase 2 EDA.**
*Histogram of physics-derived target power (W) across all 43,848 hourly samples. The distribution is strongly bimodal: a large zero-generation mass (night-time hours) and a broad generation peak during daylight, capped at P_rated = 250 W.*

![Figure 40](docs/figures/fig40_diurnal_profile_eda.png)

**Figure 40. Diurnal Irradiance Profile — Phase 2 EDA.**
*Original Phase 2 diurnal GHI profile figure, showing the mean hourly irradiance curve and its standard deviation band.*

![Figure 41](docs/figures/fig41_seasonal_monthly_eda.png)

**Figure 41. Seasonal Monthly Profile — Phase 2 EDA.**
*Monthly irradiance and power statistics generated during Phase 2 exploratory data analysis.*

---

## 6. Data Preprocessing Pipeline

### 6.1 Pipeline Overview

Raw NSRDB data passes through a six-stage pipeline before entering any model.

![Figure 5](docs/figures/fig05_preprocessing_pipeline.png)

**Figure 5. Data Preprocessing Pipeline.**
*Sequential stages from raw NSRDB download to normalized model input arrays. The Renewables.ninja 2019 dataset joins only as external labels during multi-task training; it is never included in input features and is absent from the test split entirely.*

### 6.2 Split Characteristics

The three chronological splits have comparable mean GHI and target power statistics, confirming that the temporal split does not introduce artificial easy/hard partitioning.

![Figure 6](docs/figures/fig06_data_splits.png)

**Figure 6. Chronological Train / Validation / Test Split Characteristics.**
*(a) Sample counts: 28,062 / 7,016 / 8,770. (b) Mean GHI per split — the three splits span similar irradiance ranges. (c) Mean target power per split — no significant distributional shift between train and test.*

### 6.3 Physics Target Derivation

The target variable P_bounded is computed from first-principles equations (not from measured generation data). This fact is essential to interpreting near-unity NSRDB R² values: residual models that learn the same physics formula naturally reconstruct the target almost exactly.

![Figure 8](docs/figures/fig08_physics_target.png)

**Figure 8. Physics Target Derivation.**
*(a) Scatter of physics-derived target power against GHI, with the analytical prior line overlaid. (b) Residual between target and analytical prior — the residual is near-zero, confirming that the NSRDB target is physics-derived. AR-PCNN's near-unity NSRDB R² is a physics-fidelity check, not a forecasting claim.*

### 6.4 Normalization

All 14 features are Z-score normalized using mean and standard deviation computed **exclusively on the training split**. The validation and test splits are transformed with the training-fit scaler. This is verified by the Phase 8 audit (`scaler_fit_on_train_only: PASS`).

---

## 7. Proposed Methodology

### 7.1 Research Framework

The research proceeds through nine phases, each building on the previous:

```
Phase 1–2  →  Data collection, preprocessing, physics target
Phase 3    →  Reproduce baseline PCNN (paper architecture)
Phase 4    →  Diagnose failure modes (label circularity, weak transfer, over-wide UQ)
Phase 5    →  AR-PCNN + conformal uncertainty calibration
Phase 6    →  Cross-domain multi-task learning (masked external head)
Phase 7    →  Ablation A–E, interpretability, statistical tests
Phase 8    →  Independent metric audit from saved arrays (178/178 PASS)
Phase 9    →  λ-sweep, 5-seed stability, gate analysis, PCA, regimes, noise
```

```mermaid
flowchart LR
  A[Phase 1–2<br/>Data + Physics Target] --> B[Phase 3<br/>Baseline PCNN]
  B --> C[Phase 4<br/>Diagnose Failures]
  C --> D[Phase 5<br/>AR-PCNN + UQ]
  D --> E[Phase 6<br/>Cross-Domain MT]
  E --> F[Phase 7<br/>Ablation + Stats]
  F --> G[Phase 8<br/>Metric Audit]
  G --> H[Phase 9<br/>Evidence Pack]
```

### 7.2 Core Insight

The key methodological insight is a separation of concerns:

- **Physics prior** P_physics provides a closed-form analytical estimate from irradiance and temperature.
- **Gate α** decides, per sample, how much to trust that prior (learned from data).
- **Residual r** corrects systematic deviations the prior cannot model (shading, soiling, spectral effects).
- **External head** extends the same encoder to a different PV system without altering the physics path.

This decomposition enables the physics path to remain interpretable and physically constrained while the network learns only the gap between theory and reality.

---

## 8. System and Model Architecture

### 8.1 End-to-End System Workflow

![Figure 31](docs/figures/fig31_workflow_schematic.png)

**Figure 31. End-to-End System Workflow.**
*The complete data-to-prediction pipeline, from raw NSRDB hourly records through preprocessing, model inference, and conformal uncertainty calibration to final calibrated interval output.*

### 8.2 Proposed AR-PCNN Architecture

![Figure 30](docs/figures/fig30_architecture_schematic.png)

**Figure 30. Proposed Model Architecture — AR-PCNN.**
*The shared encoder maps 14 normalized features through three FFNN layers (128→64→32) with BatchNorm, ReLU, and Dropout. Two independent heads produce the residual correction r and the adaptive gate α. The physics prior P_physics is combined as: ŷ = clamp(α·P_physics + r, 0, 1.1·P_rated).*

The full architecture as a Mermaid diagram:

```mermaid
flowchart TB
  subgraph INPUT ["Inputs"]
    X["14 Weather + Time Features<br/>(Z-score normalized)"]
    P["Analytical Physics Prior<br/>P_physics / P_rated"]
  end

  subgraph ENC ["Shared Encoder"]
    L1["Linear(14→128) + BN + ReLU + Dropout"]
    L2["Linear(128→64) + BN + ReLU + Dropout"]
    L3["Linear(64→32)  + BN + ReLU + Dropout"]
    L1 --> L2 --> L3
  end

  subgraph PHYS ["Physics Path — AR-PCNN (Models C/D/E)"]
    RH["Residual Head<br/>32→16→1"]
    GH["Gate Head<br/>32→16→1 → Sigmoid → α ∈ (0,1)"]
    COMB["ŷ = clamp(α · P_physics + r, 0, 1.1·P_rated)"]
  end

  subgraph EXT ["External Head — Phase 6 CD only"]
    EH["External Head<br/>32→16→1 → clamp(0, 11 kW)"]
    NL["Masked Ninja MSE Loss<br/>(only hours with Ninja labels)"]
  end

  subgraph UQ ["Uncertainty (Models D/E)"]
    MC["MC Dropout (50 samples)"]
    CF["Conformal Std-Scale<br/>(fitted on val, applied to test)"]
    OUT["Calibrated Interval<br/>mean ± 1.96·s·σ_MC"]
  end

  X --> L1
  L3 --> RH
  L3 --> GH
  L3 --> EH
  P --> COMB
  RH --> COMB
  GH --> COMB
  EH --> NL
  COMB --> MC --> CF --> OUT
```

### 8.3 Model Variants (Ablation Models A–E)

| Model | Architecture | NSRDB Target | External Head |
|-------|-------------|--------------|---------------|
| **A — PCNN** | Dual-branch FFNN + physics gate (paper architecture) | Physics-derived W | No |
| **B — Residual Only** | ŷ = clamp(P_physics + r), α ≡ 1 | Physics-derived W | No |
| **C — AR-PCNN** | ŷ = clamp(α·P_physics + r) | Physics-derived W | No |
| **D — AR-PCNN + UQ** | Same weights as C; conformal MC Dropout | Physics-derived W | No |
| **E — CD-Multitask** | C's physics path + external kW head | Physics-derived W | Ninja kW |

**Note:** Model D shares all weights with Model C. The only difference is the post-hoc conformal calibration applied during inference.

### 8.4 Computational Complexity

![Figure 9](docs/figures/fig09_model_complexity.png)

**Figure 9. Computational Complexity — Parameters, Inference Latency, GPU Memory.**
*(a) Trainable parameters: PCNN = 13,282; AR-PCNN = 13,794 (+512 for gate/residual heads); CD-Multitask = 14,339 (+545 for external head). (b) Inference latency < 0.016 ms per sample for all models. (c) Peak GPU memory identical at 8.77 MB — the external head adds negligible overhead.*

---

## 9. Mathematical Formulation

### 9.1 Physics Prior

The analytical photovoltaic power prior follows the temperature-corrected irradiance model:

$$P_{\text{cell}} = \eta \cdot A \cdot \text{GHI} \cdot \bigl[1 + \gamma (T - T_{\text{ref}})\bigr]$$

$$P_{\text{physics}} = \min\!\bigl(P_{\text{cell}},\; P_{\text{rated}}\bigr) \cdot \mathbf{1}[\text{GHI} > 0]$$

where η = 0.154 (panel efficiency), A = 1.63 m² (cell area), γ = −0.004 °C⁻¹ (temperature coefficient), T_ref = 25 °C, and P_rated = 250 W.

### 9.2 AR-PCNN Forward Pass

Given encoder output **h** = f_enc(**x**; θ_enc), the adaptive residual prediction is:

$$\alpha = \sigma\bigl(g_\alpha(\mathbf{h})\bigr) \in (0, 1)$$

$$r = g_r(\mathbf{h}) \in \mathbb{R}$$

$$\hat{y} = \text{clamp}\!\bigl(\alpha \cdot P_{\text{physics}} + r,\; 0,\; 1.1 \cdot P_{\text{rated}}\bigr)$$

where σ(·) is the sigmoid function, g_α and g_r are two-layer heads with 32→16→1 dimensions.

### 9.3 Physics-Constrained Loss

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MSE}} + \lambda_1 \cdot \mathcal{L}_{\text{cap}} + \lambda_2 \cdot \mathcal{L}_{\text{neg}} + \lambda_{\text{ext}} \cdot \mathcal{L}_{\text{ext}}$$

where:

$$\mathcal{L}_{\text{MSE}} = \frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)^2$$

$$\mathcal{L}_{\text{cap}} = \frac{1}{N}\sum_{i=1}^{N}\bigl[\max(0,\; \hat{y}_i - 1.1 \cdot P_{\text{rated}})\bigr]^2$$

$$\mathcal{L}_{\text{neg}} = \frac{1}{N}\sum_{i=1}^{N}\bigl[\max(0,\; -\hat{y}_i)\bigr]^2$$

$$\mathcal{L}_{\text{ext}} = \frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}}\!\bigl(\hat{y}^{\text{ext}}_i - y^{\text{ninja}}_i\bigr)^2$$

with λ₁ = λ₂ = 0.5, λ_ext ∈ {0, 0.05, 0.1, 0.25, 0.5, 1.0} swept in Phase 9, and 𝓜 = set of hours with available Ninja labels (masked — test set has zero Ninja labels by construction).

### 9.4 Conformal Uncertainty Calibration

MC Dropout generates an ensemble of T = 50 stochastic forward passes, producing predictive mean μ_MC and standard deviation σ_MC. Raw intervals frequently miss the target PICP. The conformal calibrator finds a scale factor s* on the validation set:

$$s^* = \arg\min_{s} \bigl|\text{PICP}(s) - 0.95\bigr|$$

$$\text{PI}_{95} = \bigl[\mu_{\text{MC}} - 1.96 \cdot s^* \cdot \sigma_{\text{MC}},\;\; \mu_{\text{MC}} + 1.96 \cdot s^* \cdot \sigma_{\text{MC}}\bigr]$$

For AR-PCNN: s* = 4.39. For CD-Multitask: s* = 2.27.


---

## 10. Training and Optimization

### 10.1 Training Configuration

| Hyperparameter | PCNN (Phase 3) | AR-PCNN (Phase 5) | CD-Multitask (Phase 6) |
|----------------|---------------|-------------------|------------------------|
| Optimizer | Adam | Adam | Adam |
| Learning rate | 1e-3 (halved at epoch 13) | 1e-3 | 1e-3 |
| Batch size | 256 | 256 | 256 |
| Dropout | 0.2 | 0.2 | 0.2 |
| Hidden dims | [128, 64, 32] | [128, 64, 32] | [128, 64, 32] |
| Best epoch | 20 | 37 | 2 |
| Training time | — | ~302 s (CUDA) | ~217 s (CUDA) |

### 10.2 Training and Validation Dynamics

Training loss decreases monotonically for the PCNN baseline. The AR-PCNN shows a steeper initial descent as the gate α converges from random initialization (α ≈ 0.75) toward the physics-consistent value (α ≈ 0.94).

![Figure 10](docs/figures/fig10_training_curves.png)

**Figure 10. Training Dynamics — Loss Convergence and Gate Evolution.**
*(a) PCNN training: MSE + physics penalties decrease over 20 epochs. (b) AR-PCNN training: the adaptive residual loss reaches a substantially lower floor than the PCNN. (c) Gate α convergence — the mean gate increases from 0.75 at epoch 1 to 0.94 at epoch 37, indicating progressive convergence toward physics-dominant predictions.*

### 10.3 Physics Loss Decomposition

![Figure 24](docs/figures/fig24_loss_decomposition.png)

**Figure 24. Training Loss — Validation Dynamics and Physics Constraint Components.**
*(a) AR-PCNN validation metrics (loss, MAE, RMSE) on a log scale across 52 epochs, showing clean convergence without overfitting. (b) Physics-constrained loss decomposition table: total loss = MSE + 0.5·capacity penalty + 0.5·non-negativity penalty + λ_ext·masked external MSE.*

---

## 11. Uncertainty Quantification

### 11.1 MC Dropout Sampling

During inference, Dropout layers remain active (training mode), producing stochastic predictions. Fifty forward passes yield empirical mean μ_MC and standard deviation σ_MC per sample.

**Uncalibrated performance:**
- PCNN raw: PICP = 0.9986, MPIW = 46.19 W (drastically over-covered, bands too wide)
- AR-PCNN raw: PICP = 0.742, MPIW = 0.0035 W (under-covered)

Conformal calibration corrects both.

### 11.2 Conformal Calibration Results

| Model | PICP (raw) | PICP (calibrated) | MPIW (calibrated) | Scale s* |
|-------|-----------|-------------------|-------------------|---------|
| PCNN | 0.9986 | 0.9273 | 32.36 W | — |
| AR-PCNN (D) | 0.742 | **0.9444** | 0.0152 W | 4.39 |
| CD-Multitask (E) | 0.618 | **0.9626** | 0.0144 W | 2.27 |

### 11.3 Calibrated Interval Visualization

![Figure 19](docs/figures/fig19_uncertainty_quantification.png)

**Figure 19. Uncertainty Quantification — Conformal-Calibrated MC Dropout Intervals.**
*(a) A 300-sample window of the NSRDB test set with 95% prediction intervals (orange band), observed values (black), and predicted mean (blue). The intervals track the diurnal power cycle tightly. (b) Coverage scatter: points inside the interval are shown in green; rare coverage failures appear in red. Empirical PICP = 0.9444 for AR-PCNN.*

![Figure 33](docs/figures/fig33_uq_calibration.png)

**Figure 33. Uncertainty Calibration — Model D (AR-PCNN + Conformal UQ).**
*Publication-quality calibration plot showing the transition from raw MC Dropout intervals to conformal-scaled intervals. The calibrated PICP (0.9444) closely matches the 0.95 target.*

---

## 12. Experimental Setup

### 12.1 Hardware and Software

| Component | Specification |
|-----------|--------------|
| Hardware | CUDA-capable GPU |
| Framework | PyTorch (CUDA) |
| Python | 3.11 |
| Key libraries | NumPy, pandas, scikit-learn, matplotlib, seaborn, scipy |
| Random seeds | 42 (default), 123, 456, 999, 2026 (Phase 9 stability) |

### 12.2 Experimental Protocol

All Phase 9 analyses use **frozen architectures** (no retraining of Phases 3–8 checkpoints). Phase 9 outputs write exclusively to `artifacts/phase9/` to preserve the frozen artifact history.

The five ablation models (A–E) are evaluated on the same NSRDB test split (8,770 samples, full 2020) and the same Renewables.ninja 2019 full-year evaluation (8,755 samples). The test split contains **zero Ninja labels** by construction, verified by the Phase 8 audit.

---

## 13. Evaluation Metrics

| Metric | Formula | Use |
|--------|---------|-----|
| MAE | mean(|ŷ − y|) | Primary accuracy, W or kW |
| RMSE | √mean((ŷ − y)²) | Sensitivity to large errors |
| R² | 1 − SS_res/SS_tot | Variance explained |
| MAPE | mean(|ŷ − y| / |y|) × 100 | Relative error (unreliable near zero) |
| **sMAPE** | mean(2|ŷ − y| / (|ŷ| + |y|)) × 100 | **Preferred relative metric** (bounded, stable near zero) |
| **nRMSE** | RMSE / mean(|y|) × 100 | **Preferred normalized metric** |
| PICP | mean(y ∈ [lo, hi]) | Interval coverage (target 0.95) |
| MPIW | mean(hi − lo) | Interval width |

**Unit convention:** NSRDB MAE and RMSE are in **Watts** (single TS250 panel, P_rated = 250 W). Ninja MAE and RMSE are in **kW** (10 kW system, 40 panels). These units are not interconvertible with the reference paper's absolute MAE values, which do not specify capacity clearly.

---

## 14. Results and Discussion

### 14.1 NSRDB Physics-Fidelity (PCNN Baseline)

The baseline PCNN achieves NSRDB MAE = 2.295 W and R² = 0.9976 on the test set. These strong scores reflect the model learning to replicate the analytical physics formula from which the target is derived (Phase 4 diagnosis). They are reported as physics-fidelity checks, not forecasting accuracy claims.

### 14.2 Actual vs. Predicted — NSRDB Test Set

![Figure 11](docs/figures/fig11_actual_vs_predicted.png)

**Figure 11. Actual vs. Predicted Solar Power — NSRDB Test Set.**
*(Left) PCNN: tight scatter around the 1:1 line with MAE = 2.295 W and R² = 0.9976. (Right) AR-PCNN: near-perfect reconstruction (MAE = 7.28×10⁻⁵ W, R² ≈ 1.0), confirming that the residual head fully absorbs the remaining approximation error from the physics prior. Both results are physics-fidelity checks only.*

### 14.3 Prediction Error Distribution

![Figure 12](docs/figures/fig12_error_distribution.png)

**Figure 12. Prediction Error Distributions — PCNN vs. AR-PCNN.**
*PCNN errors (left) are centred near zero with spread ≈ ±3.8 W, following an approximately Gaussian shape with slight tails corresponding to cloudy and twilight conditions. AR-PCNN errors (right) collapse to a near-degenerate distribution centred at zero with spread < 0.1 mW — a direct consequence of the residual head absorbing systematic physics-label differences.*

### 14.4 Residual Analysis

![Figure 13](docs/figures/fig13_residual_analysis.png)

**Figure 13. Residual Analysis — AR-PCNN NSRDB Test Set.**
*(a) Residual vs. fitted values showing no systematic heteroscedastic pattern — the model does not struggle in any power regime. (b) Q–Q plot of residuals, confirming near-Gaussian error structure for the AR-PCNN on the NSRDB domain.*

### 14.5 Cross-Domain Transfer — Renewables.ninja

The critical research result is the cross-domain Ninja R² under multi-task learning.

| Model | Ninja R² (full 2019) | Ninja R² (val holdout) | Ninja MAE (kW) |
|-------|---------------------|----------------------|----------------|
| A: PCNN | 0.5398 | — | 0.874 |
| B: Residual Only | 0.4921 | — | 0.912 |
| C: AR-PCNN | 0.4921 | — | 0.912 |
| D: AR-PCNN + UQ | 0.4921 | — | 0.912 |
| **E: CD-Multitask** | **0.8639** | **0.8143** | **0.504** |
| CD-Finetune (failed) | −0.5149 | −0.5104 | 1.632 |

The frozen-encoder fine-tune strategy **fails** (Ninja R² = −0.515), confirming that simultaneous multi-task training is essential — the shared encoder must adapt while both objectives are active.

![Figure 15](docs/figures/fig15_cross_domain_comparison.png)

**Figure 15. Cross-Domain Transfer Performance — Renewables.ninja Full 2019.**
*(a) Ninja R² across all four models. Models A–D achieve ≈ 0.49–0.54, insufficient for practical use. CD-Multitask (E) reaches 0.864. The fine-tune strategy (not shown as a separate bar because it is structurally a failed variant) achieves R² = −0.515, confirming it as a negative result. (b) Corresponding Ninja MAE in kW.*

### 14.6 Cross-Domain Scatter and Error Analysis

![Figure 29](docs/figures/fig29_ninja_actual_vs_predicted.png)

**Figure 29. Cross-Domain Prediction — CD-Multitask on Renewables.ninja.**
*(a) Actual vs. predicted 10 kW system power, showing coherent scatter around the 1:1 line. (b) Error distribution for the external head — centred near zero with moderate spread, reflecting genuine forecasting variability rather than physics-label reconstruction.*

![Figure 42](docs/figures/fig42_multitask_ninja_diag.png)

**Figure 42. CD-Multitask Ninja Diagnostic.**
*Publication-quality scatter and diagnostic plot for the multitask external head on the Renewables.ninja evaluation set.*

![Figure 43](docs/figures/fig43_multitask_nsrdb_scatter.png)

**Figure 43. CD-Multitask NSRDB Scatter — Phase 6.**
*Actual vs. predicted scatter for the NSRDB physics path under multitask training. Near-perfect reconstruction confirms the physics path is unharmed by the multi-task objective.*

![Figure 44](docs/figures/fig44_multitask_uncertainty.png)

**Figure 44. CD-Multitask Uncertainty Bands — Phase 6.**
*Calibrated prediction intervals for the CD-Multitask model on the NSRDB test set, showing tight coverage consistent with the 0.95 target PICP.*


---

## 15. Comparative Analysis

### 15.1 Full Ablation Metrics Summary

The table below is reproduced from verified arrays (Phase 8 audit: 178/178 PASS). All NSRDB metrics are for the 8,770-sample test set; Ninja R² is for the 8,755-sample full-2019 evaluation.

| Model | NSRDB MAE (W) | NSRDB RMSE (W) | NSRDB R² | Ninja R² | PICP (cal.) | MPIW (cal.) | Feasible |
|-------|--------------|----------------|----------|----------|-------------|-------------|---------|
| A: PCNN | 2.2947 | 3.7612 | 0.9976 | 0.5398 | 0.9273 | 32.356 W | 1.000 |
| B: Residual Only | 6.7×10⁻⁶ | 1.1×10⁻⁵ | ≈1.0 | 0.4921 | 0.9725 | 1.1×10⁻⁴ W | 1.000 |
| C: AR-PCNN | 7.3×10⁻⁵ | 7.4×10⁻⁵ | ≈1.0 | 0.4921 | 0.9417 | 0.0141 W | 1.000 |
| D: AR-PCNN+UQ | 7.3×10⁻⁵ | 7.4×10⁻⁵ | ≈1.0 | 0.4921 | **0.9417** | 0.0141 W | 1.000 |
| **E: CD-Multitask** | 2.5×10⁻⁴ | 2.2×10⁻³ | ≈1.0 | **0.8639** | **0.9678** | 0.0148 W | 1.000 |

*Feasible fraction = 1.000 is guaranteed architecturally by the hard clamp — it is not a learned achievement.*

![Figure 14](docs/figures/fig14_model_comparison.png)

**Figure 14. Ablation Study — Comparative Evaluation Across All Five Models.**
*(a) NSRDB MAE on a log scale — residual and AR-PCNN models reduce MAE by over 4 orders of magnitude relative to the PCNN baseline. (b) NSRDB RMSE on log scale. (c) Cross-domain Ninja R² — only CD-Multitask achieves practically useful transfer performance. (d) Calibrated PICP — Model D and E meet the 0.95 target after conformal calibration.*

### 15.2 Publication-Quality Ablation Bars

![Figure 32](docs/figures/fig32_ablation_bars.png)

**Figure 32. Ablation Comparison Bars (Phase 7 Publication Figure).**
*Three-panel publication figure showing NSRDB R², Ninja R², and calibrated PICP side-by-side for all five ablation models. Generated during Phase 7 from saved prediction arrays.*

### 15.3 Phase Progression

![Figure 26](docs/figures/fig26_phase_progression.png)

**Figure 26. Phased Research Progression.**
*(a) NSRDB MAE decreases from 2.295 W (PCNN) to 7.28×10⁻⁵ W (AR-PCNN) to 2.55×10⁻⁴ W (CD-Multitask — slight increase due to the multi-task objective introducing competing gradients on the shared encoder). (b) Ninja R² progresses from 0.540 → 0.492 → 0.864 across the three main model families. (c) PICP calibration improves from an over-covered PCNN baseline to a tightly targeted conformal interval.*

### 15.4 Holistic Radar Comparison

![Figure 23](docs/figures/fig23_radar_comparison.png)

**Figure 23. Holistic Radar Comparison — All Five Ablation Models.**
*Five-axis radar chart comparing Ninja R², calibrated PICP, feasibility fraction, physics consistency score, and inverse-normalised NSRDB MAE. CD-Multitask (E) dominates the Ninja R² axis while maintaining physics consistency. Residual-only (B) achieves the best NSRDB axis but fails at cross-domain transfer.*

---

## 16. Ablation Study

### 16.1 Ablation Design

The ablation isolates five architectural decisions by comparing models A through E:

| Step | Component Added | Purpose |
|------|----------------|---------|
| A → B | Residual correction r | Does learning a correction over the physics prior help? |
| B → C | Adaptive gate α | Does dynamic physics trust improve reconstruction? |
| C → D | Conformal calibration | Does post-hoc scaling fix PICP? |
| D → E | External head + multi-task | Does the external Ninja head solve domain shift? |

**Statistical significance:** Wilcoxon signed-rank tests (p < 0.05 for all pairwise comparisons vs. Model A). Wilcoxon statistic = 0.0, p ≈ 0 for all improved models — the improvements are not due to random variation.

### 16.2 Key Ablation Finding

The ablation reveals a clear hierarchy of contributions:

- **Residual and gate** (A→B, B→C): entirely responsible for near-unity NSRDB R². However, this improvement is on physics-derived labels — it is a reconstruction, not a forecasting gain.
- **Conformal calibration** (C→D): the only mechanism that reliably fixes PICP. Raw MC Dropout intervals are severely under-covered (PICP = 0.68 for Model C).
- **Multi-task external head** (D→E): the **only** component that improves Ninja R². Adding residuals, gates, or calibration alone does not address domain shift.

```
Physics reconstruction quality   →  residual head + gate
Reliable uncertainty intervals   →  conformal calibration
Cross-domain Ninja improvement   →  multi-task external head
```

### 16.3 Error Analysis

![Figure 34](docs/figures/fig34_error_analysis.png)

**Figure 34. Error Analysis Comparison — All Five Models (Phase 7).**
*Publication-quality error analysis across models A–E, showing MAE, RMSE, and error distribution characteristics.*

### 16.4 Interpretability — Gate α

The gate α provides a physically meaningful interpretability signal: it quantifies the model's confidence in the analytical physics prior, sample by sample.

![Figure 36](docs/figures/fig36_interpretability_C.png)

**Figure 36. Gate α Interpretability — AR-PCNN (Model C).**
*Gate α values as a function of GHI and time-of-day. During peak irradiance hours α ≈ 1.0, indicating full trust in the physics prior. At twilight and night, α decreases to ≈ 0.75, reflecting higher uncertainty in the physics model for near-zero irradiance conditions.*

![Figure 37](docs/figures/fig37_interpretability_E.png)

**Figure 37. Gate α Interpretability — CD-Multitask (Model E).**
*After multi-task training the gate α is nearly constant at ≈ 0.9996 across all conditions (std = 0.00087), compared to std = 0.084 for Model C. This suggests that the multi-task objective stabilises the physics trust factor at near-unity.*

![Figure 18](docs/figures/fig18_gate_interpretability.png)

**Figure 18. Adaptive Gate α — Physics Trust Factor by Time of Day.**
*(a) Gate α distribution split by daytime (06:00–18:00) and night-time hours. During daylight, α concentrates tightly at 1.0; at night it spreads down to 0.75, with a mean of 0.886. (b) Diurnal profile of mean α — the gate rises to 1.0 at solar noon and decreases toward dawn and dusk.*

### 16.5 Residual Magnitude Analysis

![Figure 48](docs/figures/fig48_exp03_residual.png)

**Figure 48. Residual Analysis (Phase 9 Exp3).**
*Mean absolute residual |r| across regimes for AR-PCNN and CD-Multitask. AR-PCNN achieves mean |r| = 7.46×10⁻⁵ W (essentially zero — consistent with physics-derived labels). CD-Multitask shows slightly higher residuals (2.06×10⁻⁴ W) due to the competing multi-task gradients on the shared encoder.*

![Figure 28](docs/figures/fig28_residual_vs_ghi.png)

**Figure 28. Residual Magnitude vs. GHI — AR-PCNN and CD-Multitask.**
*Scatter of |r| against GHI with binned means. For AR-PCNN the residual is uniformly near-zero across the irradiance range. For CD-Multitask, residuals are slightly elevated at medium GHI values, coinciding with the regime where multi-task gradients are most active.*

---

## 17. Phase 9 Evidence Pack

Nine experiments under `src/analysis/phase9/` provide additional evidence on model behaviour. Architectures are frozen; all Phase 9 outputs are isolated in `artifacts/phase9/`.

### 17.1 λ_external Sensitivity (Exp 1)

![Figure 16](docs/figures/fig16_lambda_sensitivity.png)

**Figure 16. λ_external Sensitivity — Ninja R² and PICP vs. Loss Weight.**
*(a) Ninja R² across six λ values (0, 0.05, 0.1, 0.25, 0.5, 1.0). λ=0 is an untrained-head control (no Ninja supervision → R² = −0.51). Performance is stable across λ ∈ {0.05, 0.1, 0.25, 0.5, 1.0} with Ninja R² ranging 0.861–0.871. Peak near λ=0.25 (R² = 0.871). (b) PICP plateaus near the 0.95 target for λ ≥ 0.25.*

![Figure 45](docs/figures/fig45_exp01_lambda.png)

**Figure 45. λ_external Sensitivity — Phase 9 Exp1 Publication Figure.**
*Original Phase 9 Exp1 figure showing the full λ sensitivity analysis with both Ninja R² and NSRDB MAE responses.*

| λ_ext | Ninja R² | PICP |
|-------|----------|------|
| 0.00 | −0.512 *(control)* | 0.849 |
| 0.05 | 0.861 | 0.719 |
| 0.10 | 0.871 | 0.788 |
| **0.25** | **0.871** | 0.942 |
| 0.50 | 0.863 | 0.963 |
| 1.00 | 0.863 | 0.956 |

### 17.2 Gate α Analysis (Exp 2)

![Figure 46](docs/figures/fig46_exp02_gate_ar.png)

**Figure 46. Gate α Analysis — AR-PCNN (Phase 9 Exp2).**
*Detailed gate analysis showing α as a function of GHI and hour-of-day. Daytime mean α = 1.000; night-time mean α = 0.886; overall std = 0.084.*

![Figure 47](docs/figures/fig47_exp02_gate_cd.png)

**Figure 47. Gate α Analysis — CD-Multitask (Phase 9 Exp2).**
*After multi-task training, α converges to near-unity across all conditions (mean = 0.9996, std = 0.00087, range 0.994–1.000).*

### 17.3 Multi-Seed Stability (Exp 4)

![Figure 17](docs/figures/fig17_multi_seed_stability.png)

**Figure 17. Multi-Seed Stability — 5 Independent Runs at λ_ext = 1.0.**
*(a) Per-seed Ninja R² bars with mean and ±1σ band. All five seeds (42, 123, 456, 999, 2026) produce R² in the range 0.864–0.899. (b) Box-and-strip plot confirming tight distribution. The seed-to-seed variability (std = 0.014) is small relative to the PCNN→CD improvement (Δ ≈ 0.32).*

| Seed | Ninja R² | NSRDB MAE (W) | PICP |
|------|----------|---------------|------|
| 42 | 0.8639 | 2.55×10⁻⁴ | 0.9644 |
| 123 | 0.8990 | 5.91×10⁻³ | 0.9504 |
| 456 | 0.8666 | 2.73×10⁻⁴ | 0.9555 |
| 999 | 0.8812 | 1.67×10⁻⁴ | 0.9515 |
| 2026 | 0.8755 | 3.43×10⁻⁴ | 0.8976 |
| **mean ± std** | **0.877 ± 0.014** | — | — |

![Figure 49](docs/figures/fig49_exp04_multiseed.png)

**Figure 49. Multi-Seed Stability — Phase 9 Exp4 Publication Figure.**
*Original Phase 9 Exp4 figure showing the five-seed stability analysis with violin plots and individual run markers.*

### 17.4 Feature Importance (Exp 6)

![Figure 7](docs/figures/fig07_feature_importance.png)

**Figure 7. Feature Importance — Permutation Analysis on the AR-PCNN Physics Path.**
*Solar Zenith Angle and hour_cos show the strongest positive importance (permuting them increases MAE). GHI and Relative Humidity show negative importance scores, which on a physics-derived target is expected: the analytical prior already accounts for GHI directly, so removing GHI from the data-path barely affects performance relative to the prior.*

![Figure 51](docs/figures/fig51_exp06_importance.png)

**Figure 51. Feature Importance — Full Phase 9 Exp6 Analysis.**
*Three-model comparison of permutation importance for physics path (PCNN, AR-PCNN) and external head (CD-Multitask). The external head relies more heavily on GHI and DNI than the physics path, consistent with direct irradiance-to-power mapping without the analytical prior.*

### 17.5 Latent-Space PCA (Exp 7)

![Figure 22](docs/figures/fig22_pca_embeddings.png)

**Figure 22. Latent-Space PCA — Before and After Multi-Task Training.**
*(Left) AR-PCNN encoder PCA: latent representations separate primarily along a single axis correlated with domain (NSRDB vs. Ninja). (Right) After multi-task training in CD-Multitask: the two domains intermingle in PCA space, suggesting the shared encoder has learned domain-agnostic irradiance representations.*

![Figure 52](docs/figures/fig52_exp07_pca_after.png)

**Figure 52. PCA Embedding — After Multi-Task (CD-Multitask) — Phase 9 Exp7.**
*Full Phase 9 Exp7 PCA visualisation of the CD-Multitask encoder's latent space, coloured by domain label.*

![Figure 53](docs/figures/fig53_exp07_pca_before.png)

**Figure 53. PCA Embedding — Before Multi-Task (AR-PCNN) — Phase 9 Exp7.**
*Full Phase 9 Exp7 PCA visualisation of the AR-PCNN encoder's latent space before multi-task training, showing the domain separation that multi-task learning subsequently reduces.*

### 17.6 Regime-Wise Errors (Exp 8)

![Figure 20](docs/figures/fig20_regime_errors.png)

**Figure 20. Regime-Wise Prediction Error — Time of Day and GHI Level.**
*(a) MAE by time-of-day regime (morning/afternoon/evening/night). The PCNN fails severely during evening and night hours (MAE ≈ 0.5–1.1 W) where low-irradiance physics approximations break down. AR-PCNN and CD-Multitask maintain near-zero MAE across all regimes. (b) MAE by GHI level — the PCNN degrades most sharply at high irradiance, where the dual-branch gating is insufficient.*

![Figure 54](docs/figures/fig54_exp08_regime.png)

**Figure 54. Regime Errors — Phase 9 Exp8 Publication Figure.**
*Full regime-stratified error analysis from Phase 9.*

### 17.7 Noise Robustness (Exp 9)

![Figure 55](docs/figures/fig55_exp09_noise.png)

**Figure 55. Input Noise Robustness — Phase 9 Exp9.**
*Model performance degradation under increasing Gaussian noise added to input features. AR-PCNN and CD-Multitask show greater resilience than the baseline PCNN owing to the physics prior acting as a regulariser.*

### 17.8 Computational Performance (Exp 5)

![Figure 50](docs/figures/fig50_exp05_runtime.png)

**Figure 50. Computational Complexity — Phase 9 Exp5.**
*Parameter count, inference latency per sample, and GPU memory for all three model families. CD-Multitask adds 545 parameters (4.1% over AR-PCNN) and 0.6 ms/sample inference overhead — negligible for practical deployment.*

---

## 18. Limitations and Important Caveats

The following points must be understood before citing numerical results.

**1. NSRDB labels are physics-derived.** The target variable is computed from the same analytical formula the model partially implements. Near-unity NSRDB R² (models B–E) is a physics-label consistency check, not a forecasting accuracy claim. The model is not predicting measured generation; it is reconstructing a formula.

**2. Prefer Ninja val-holdout R² (0.81) as the primary transfer estimate.** Full-2019 R² (0.86) includes early-2019 hours that partially overlap with the training window that saw masked Ninja supervision. The validation holdout (R² = 0.814) is the cleaner estimate.

**3. λ=0 is an untrained-head control, not a failure.** At λ=0, the external head receives zero gradient from Ninja labels and produces random Ninja predictions (R² ≈ −0.51). This is expected and confirms that the multi-task signal is entirely responsible for the improvement.

**4. Frozen fine-tune fails (R² = −0.515).** Freezing the physics encoder before fine-tuning on Ninja labels causes catastrophic regression. This is a reproducible negative result, not a hyperparameter problem.

**5. Site coordinates.** The NSRDB query point (13.06°N, 80.25°E) is approximately 25 km from the VITCC campus location used in the reference paper. Absolute MAE values from the two studies are not directly comparable. The reference paper's MAE (e.g., 0.0213) does not specify capacity or units clearly enough for conversion.

**6. NSRDB MAE units are Watts (single panel).** Ninja MAE units are kW (10 kW system, 40 panels). Never cross-compare these without explicit unit conversion.

**7. PICP and MPIW are sensitive to the number of MC samples** and the random state. Report calibrated PICP with seed and n_mc specified.

**8. sMAPE and nRMSE are preferred over MAPE** for relative error reporting near zero irradiance. MAPE inflates to 100%–166% at twilight hours.

---

## 19. Future Work

| Direction | Rationale |
|-----------|-----------|
| Measured generation labels | Replace physics-derived NSRDB target with actual meter data to produce genuine forecasting results |
| Temporal models (LSTM, Transformer) | GHI and power exhibit strong autocorrelation; sequential models may capture multi-step dependencies |
| Multi-site transfer | Extend the multi-task head to multiple geographic locations simultaneously |
| Online conformal prediction | Adapt calibration scale s* dynamically as data distribution drifts seasonally |
| Probabilistic output heads | Replace MC Dropout with mixture density networks or normalizing flows for sharper interval estimates |
| Explainability | SHAP values or integrated gradients on the encoder to explain individual predictions |
| Production deployment | Wrap inference in a REST API (see `api/`) with hardware performance benchmarking |

---

## 20. Conclusion

This research demonstrates that physics-constrained neural networks for solar power forecasting can be substantially improved through three complementary mechanisms. The adaptive residual architecture (AR-PCNN) replaces fixed physics weighting with a learned gate α that dynamically balances the analytical prior against a data-driven correction, reducing NSRDB MAE from 2.295 W to 7.28×10⁻⁵ W. Conformal post-hoc calibration converts under-covered MC Dropout intervals (PICP = 0.742) into practically reliable 95% prediction bands (PICP = 0.944). Cross-domain multi-task learning lifts Renewables.ninja transfer R² from ≈ 0.49 to 0.864, with 5-seed mean 0.877 ± 0.014, demonstrating that simultaneous multi-task training is the key mechanism — the frozen-encoder fine-tune alternative fails reproducibly at R² = −0.515.

The phase 8 audit (178/178 checks) independently verifies every reported metric from saved prediction arrays, providing a fully traceable evidence chain between headline numbers and raw data. All artifacts, training configurations, and analysis scripts are preserved to support reproduction.

**Primary scientific claim:** masked multi-task learning lifts Renewables.ninja cross-domain R² from ≈ 0.49 to ≈ 0.86 (val-holdout ≈ 0.81, 5-seed mean 0.877 ± 0.014 at λ_ext = 1.0).


---

## 21. Repository Structure

```text
Solar-PCNN-Research/
│
├── README.md                        ← This document
├── requirements.txt                 ← Thin wrapper → Documentation/requirements.txt
│
├── docs/
│   └── figures/                     ← 55 generated figures (fig01–fig55)
│       ├── fig01_dataset_overview.png
│       ├── fig02_correlation_heatmap.png
│       ├── fig03_feature_distributions.png
│       ├── fig04_diurnal_seasonal.png
│       ├── fig05_preprocessing_pipeline.png
│       ├── fig06_data_splits.png
│       ├── fig07_feature_importance.png
│       ├── fig08_physics_target.png
│       ├── fig09_model_complexity.png
│       ├── fig10_training_curves.png
│       ├── fig11_actual_vs_predicted.png
│       ├── fig12_error_distribution.png
│       ├── fig13_residual_analysis.png
│       ├── fig14_model_comparison.png
│       ├── fig15_cross_domain_comparison.png
│       ├── fig16_lambda_sensitivity.png
│       ├── fig17_multi_seed_stability.png
│       ├── fig18_gate_interpretability.png
│       ├── fig19_uncertainty_quantification.png
│       ├── fig20_regime_errors.png
│       ├── fig21_noise_robustness.png
│       ├── fig22_pca_embeddings.png
│       ├── fig23_radar_comparison.png
│       ├── fig24_loss_decomposition.png
│       ├── fig25_metrics_table.png
│       ├── fig26_phase_progression.png
│       ├── fig27_audit_summary.png
│       ├── fig28_residual_vs_ghi.png
│       ├── fig29_ninja_actual_vs_predicted.png
│       ├── fig30_architecture_schematic.png  ← Phase 7 publication
│       ├── fig31_workflow_schematic.png
│       ├── fig32_ablation_bars.png
│       ├── fig33_uq_calibration.png
│       ├── fig34_error_analysis.png
│       ├── fig35_error_by_regime.png
│       ├── fig36_interpretability_C.png
│       ├── fig37_interpretability_E.png
│       ├── fig38–fig41  ← EDA originals
│       ├── fig42–fig44  ← Phase 6 cross-domain
│       └── fig45–fig55  ← Phase 9 experiments
│
├── src/
│   ├── data/                        ← Pipeline (pipeline.py)
│   ├── models/
│   │   ├── pcnn.py                  ← Baseline PCNN (dual-branch)
│   │   ├── ar_pcnn.py               ← AR-PCNN (adaptive gate + residual)
│   │   ├── ar_pcnn_cd.py            ← Cross-domain multi-task wrapper
│   │   ├── loss.py                  ← Physics-constrained loss
│   │   ├── metrics.py               ← MAE / RMSE / R² / sMAPE / nRMSE
│   │   └── conformal.py             ← Conformal UQ calibrator
│   ├── training/
│   │   ├── train.py                 ← Phase 3 PCNN training
│   │   ├── train_ar_pcnn.py         ← Phase 5 AR-PCNN training
│   │   ├── train_ar_pcnn_cd.py      ← Phase 6 CD training
│   │   ├── evaluate*.py             ← Evaluation scripts
│   │   ├── uncertainty*.py          ← MC Dropout + conformal
│   │   └── case1_*.py               ← Renewables.ninja evaluation
│   ├── analysis/
│   │   ├── phase4_analyze.py        ← Failure mode diagnosis
│   │   ├── phase7_run.py            ← Ablation A–E runner
│   │   ├── phase8_audit.py          ← Independent metric audit
│   │   └── phase9/                  ← 9 experiment scripts
│   └── visualization/
│       └── generate_figures.py      ← README figure generator (this session)
│
├── artifacts/
│   ├── checkpoints/                 ← Frozen Phase 3–6 model weights (*.pt)
│   ├── metrics/                     ← JSON summaries + NPZ prediction arrays
│   └── phase9/
│       ├── checkpoints/             ← Phase 9-only weights
│       ├── configs/                 ← Per-run YAML (records λ, seed)
│       ├── csv/                     ← Experiment result tables
│       ├── metrics/                 ← Train-time JSON summaries
│       └── reports/                 ← Per-experiment markdown notes
│
├── data/
│   ├── processed/                   ← Split CSVs, scaler, phase2 summary
│   └── figures/                     ← Original EDA and phase figures
│
├── configs/                         ← YAML training configurations
├── Documentation/                   ← All phase reports, summary, interpret guide
└── api/                             ← Flask prediction API
```

---

## 22. Installation and Execution

### Environment Setup

```powershell
cd E:\Solar-PCNN-Research
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Use the **project `.venv`** (CUDA PyTorch). The system Python Store App often breaks Torch (`torchgen.model` import errors).

### Generate README Figures

```powershell
python -m src.visualization.generate_figures
# Output: docs/figures/ — 55 PNGs at 300 DPI
```

### Phase 2 — Data Preprocessing

```powershell
python -m src.data.pipeline
```

### Phase 3 — Baseline PCNN

```powershell
python -m src.training.train
python -m src.training.evaluate --split test
python -m src.training.case1_ninja
python -m src.training.uncertainty --split test --n-samples 50
```

### Phase 5 — AR-PCNN

```powershell
python -m src.training.train_ar_pcnn
python -m src.training.evaluate_ar_pcnn --split test
python -m src.training.case1_ar_pcnn
python -m src.training.uncertainty_ar_pcnn --n-samples 50
python -m src.training.compare_phase5
```

### Phase 6 — Cross-Domain Multi-Task

```powershell
python -m src.training.train_ar_pcnn_cd --strategy both
python -m src.training.evaluate_ar_pcnn_cd --strategy both
python -m src.training.uncertainty_ar_pcnn_cd --strategy both --n-samples 50
python -m src.training.compare_phase6
```

### Phase 7 — Ablation and Validation

```powershell
python -m src.analysis.phase7_run --n-mc 30
```

### Phase 8 — Independent Metric Audit

```powershell
python -m src.analysis.phase8_audit
# Expected: 178/178 PASS, publication_readiness: "READY with caveats"
```

### Phase 9 — Evidence Pack

```powershell
# Analysis only (frozen checkpoints, ~minutes)
python -m src.analysis.phase9.run_all --skip-train

# Full λ-sweep + multi-seed training (~25 min on GPU)
python -m src.analysis.phase9.run_all
```

---

## 23. Reproducibility

### Verify Headline Numbers from Raw Artifacts

Every headline metric can be verified directly from saved artifacts without re-running any training:

```powershell
# Multi-seed Ninja R² and λ_external columns
Get-Content artifacts\phase9\csv\exp04_multi_seed_runs.csv

# Confirm λ_external=1.0 in machine-written summaries
Get-Content artifacts\phase9\metrics\summary_seed42.json |
  ConvertFrom-Json | Select-Object seed, lambda_external, tag

# λ-sweep (seed 42 × 6 λ values)
Get-Content artifacts\phase9\csv\exp01_lambda_sensitivity.csv

# Phase 8 audit result
Get-Content artifacts\metrics\phase8_audit.json |
  ConvertFrom-Json | Select-Object -ExpandProperty publication_readiness
```

### Data Integrity Checks (Phase 7/8)

| Check | Result |
|-------|--------|
| No timestamp overlap between splits | ✓ PASS |
| Chronological order maintained | ✓ PASS |
| Scaler fitted on train only | ✓ PASS |
| Ninja labels absent from test split | ✓ PASS |
| CD loss masks external labels correctly | ✓ PASS |
| Ninja not in feature columns | ✓ PASS |
| All 178 metric checks from arrays | ✓ PASS |

### Citation Context

This codebase reproduces and extends:

> *Physics-constrained neural networks for reliable solar power forecasting with uncertainty quantification*, Results in Engineering, Volume 29, Article 109521, 2026.

This is a research implementation for fair comparison, diagnostics, and publication-oriented evidence. It is **not** a production forecasting service and does **not** claim to match or exceed the reference paper's specific numeric results (which use a different site, panel count, and measurement system).

---

## 24. References

The following references informed the methodology, datasets, and evaluation protocol used in this repository.

1. **Reference paper:** *Physics-constrained neural networks for reliable solar power forecasting with uncertainty quantification*. Results in Engineering, Volume 29, Article 109521, 2026.

2. Sengupta, M., et al. (2018). *The National Solar Radiation Data Base (NSRDB)*. Renewable and Sustainable Energy Reviews, 89, 51–60.

3. Pfenninger, S., & Staffell, I. (2016). *Long-term patterns of European PV output using 30 years of validated hourly reanalysis and satellite data*. Energy, 114, 1251–1265. [Renewables.ninja]

4. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. [Conformal prediction]

5. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks*. Journal of Computational Physics, 378, 686–707.

6. Gal, Y., & Ghahramani, Z. (2016). *Dropout as a Bayesian approximation*. ICML 2016. [MC Dropout]

7. Kingma, D. P., & Ba, J. (2014). *Adam: A method for stochastic optimization*. arXiv:1412.6980.

8. Ioffe, S., & Szegedy, C. (2015). *Batch normalization*. ICML 2015.

---

<div align="center">

**Status**

```
Phases 1–9  COMPLETE  |  Architecture FROZEN  |  Audit 178/178 PASS
Primary claim:  CD-Multitask Ninja R² = 0.86 (val-holdout 0.81)
Multi-seed:     0.877 ± 0.014 @ λ_ext=1.0  (5 seeds, YAML+JSON verified)
λ-sweep:        Ninja peaks at λ≈0.25; λ=0 is untrained-head control
NSRDB results:  Physics-fidelity consistency check only (labels physics-derived)
Figures:        55 total  |  29 newly generated from actual data
```

</div>

---

*Generated with [`src/visualization/generate_figures.py`](src/visualization/generate_figures.py) — all figures produced from actual project artifacts, no stock images.*

---

## Figure Inventory

Complete inventory of all 55 figures in `docs/figures/`. Figures fig01–fig29 were generated by `src/visualization/generate_figures.py` from actual project data and experimental artifacts. Figures fig30–fig55 are copies of publication-quality figures produced during Phases 6–9.

| Figure | Title | Source Data | File | README Section |
|--------|-------|-------------|------|----------------|
| Fig 01 | Dataset Overview | NSRDB full CSV + target_power | fig01_dataset_overview.png | §5.1 |
| Fig 02 | Feature Correlation Matrix | train_raw.csv | fig02_correlation_heatmap.png | §5.2 |
| Fig 03 | Feature Distributions | train_raw.csv | fig03_feature_distributions.png | §5.3 |
| Fig 04 | Diurnal & Seasonal Profiles | nsrdb_model_ready_raw.csv | fig04_diurnal_seasonal.png | §5.4 |
| Fig 05 | Preprocessing Pipeline | Conceptual (actual stage names) | fig05_preprocessing_pipeline.png | §6.1 |
| Fig 06 | Data Split Characteristics | train/val/test_raw.csv | fig06_data_splits.png | §6.2 |
| Fig 07 | Feature Importance (AR-PCNN) | exp06_importance_physics_ar.csv | fig07_feature_importance.png | §17.4 |
| Fig 08 | Physics Target Derivation | nsrdb_model_ready_raw.csv | fig08_physics_target.png | §6.3 |
| Fig 09 | Model Complexity | exp05_runtime_complexity.csv | fig09_model_complexity.png | §8.4 |
| Fig 10 | Training Curves | train_history.json + ar_pcnn_train_history.json | fig10_training_curves.png | §10.2 |
| Fig 11 | Actual vs Predicted (NSRDB) | predictions_test.npz + ar_pcnn_predictions_test.npz | fig11_actual_vs_predicted.png | §14.2 |
| Fig 12 | Error Distributions | predictions_test.npz + ar_pcnn_predictions_test.npz | fig12_error_distribution.png | §14.3 |
| Fig 13 | Residual Analysis | ar_pcnn_predictions_test.npz | fig13_residual_analysis.png | §14.4 |
| Fig 14 | Model Comparison Bars | phase7_report.json | fig14_model_comparison.png | §15.1 |
| Fig 15 | Cross-Domain Comparison | phase6_comparison.json | fig15_cross_domain_comparison.png | §14.5 |
| Fig 16 | λ Sensitivity | exp01_lambda_sensitivity.csv | fig16_lambda_sensitivity.png | §17.1 |
| Fig 17 | Multi-Seed Stability | exp04_multi_seed_runs.csv | fig17_multi_seed_stability.png | §17.3 |
| Fig 18 | Gate α Interpretability | ar_pcnn_predictions_test.npz + test_raw.csv | fig18_gate_interpretability.png | §16.4 |
| Fig 19 | Uncertainty Quantification | ar_pcnn_uncertainty_test.npz | fig19_uncertainty_quantification.png | §11.3 |
| Fig 20 | Regime-Wise Errors | exp08_regime_errors.csv | fig20_regime_errors.png | §17.6 |
| Fig 21 | Noise Robustness | exp09_noise_robustness.csv | fig21_noise_robustness.png | §17.7 |
| Fig 22 | PCA Embeddings | exp07_pca_*.csv | fig22_pca_embeddings.png | §17.5 |
| Fig 23 | Radar Comparison | phase7_report.json | fig23_radar_comparison.png | §15.4 |
| Fig 24 | Loss Decomposition | ar_pcnn_train_history.json | fig24_loss_decomposition.png | §10.3 |
| Fig 25 | Metrics Table | phase7_report.json | fig25_metrics_table.png | §15.1 |
| Fig 26 | Phase Progression | phase5/6_comparison.json | fig26_phase_progression.png | §15.3 |
| Fig 27 | Audit Summary | phase8_audit.json | fig27_audit_summary.png | §16.5* |
| Fig 28 | Residual vs GHI | ar_pcnn + cd_multitask prediction NPZs | fig28_residual_vs_ghi.png | §16.5 |
| Fig 29 | Ninja Actual vs Predicted | ar_pcnn_cd_multitask_ninja_full_external.npz | fig29_ninja_actual_vs_predicted.png | §14.6 |
| Fig 30 | Architecture Schematic | Phase 7 publication figure | fig30_architecture_schematic.png | §8.2 |
| Fig 31 | Workflow Schematic | Phase 7 publication figure | fig31_workflow_schematic.png | §8.1 |
| Fig 32 | Ablation Bars | Phase 7 publication figure | fig32_ablation_bars.png | §15.2 |
| Fig 33 | UQ Calibration (Model D) | Phase 7 publication figure | fig33_uq_calibration.png | §11.3 |
| Fig 34 | Error Analysis Comparison | Phase 7 publication figure | fig34_error_analysis.png | §16.3 |
| Fig 35 | Error by Regime | Phase 7 publication figure | fig35_error_by_regime.png | §16.3 |
| Fig 36 | Interpretability C (AR-PCNN) | Phase 7 publication figure | fig36_interpretability_C.png | §16.4 |
| Fig 37 | Interpretability E (CD-MT) | Phase 7 publication figure | fig37_interpretability_E.png | §16.4 |
| Fig 38 | Correlation Heatmap (EDA) | Phase 2 EDA figure | fig38_correlation_heatmap_eda.png | §5.2 |
| Fig 39 | Target Distribution (EDA) | Phase 2 EDA figure | fig39_target_distribution_eda.png | §5.4 |
| Fig 40 | Diurnal Profile (EDA) | Phase 2 EDA figure | fig40_diurnal_profile_eda.png | §5.4 |
| Fig 41 | Seasonal Monthly (EDA) | Phase 2 EDA figure | fig41_seasonal_monthly_eda.png | §5.4 |
| Fig 42 | Multitask Ninja Diagnostic | Phase 6 figure | fig42_multitask_ninja_diag.png | §14.6 |
| Fig 43 | Multitask NSRDB Scatter | Phase 6 figure | fig43_multitask_nsrdb_scatter.png | §14.6 |
| Fig 44 | Multitask Uncertainty | Phase 6 figure | fig44_multitask_uncertainty.png | §14.6 |
| Fig 45 | λ Sensitivity (Phase 9) | Phase 9 Exp1 figure | fig45_exp01_lambda.png | §17.1 |
| Fig 46 | Gate AR-PCNN (Phase 9) | Phase 9 Exp2 figure | fig46_exp02_gate_ar.png | §17.2 |
| Fig 47 | Gate CD-Multitask (Phase 9) | Phase 9 Exp2 figure | fig47_exp02_gate_cd.png | §17.2 |
| Fig 48 | Residual Analysis (Phase 9) | Phase 9 Exp3 figure | fig48_exp03_residual.png | §16.5 |
| Fig 49 | Multi-Seed (Phase 9) | Phase 9 Exp4 figure | fig49_exp04_multiseed.png | §17.3 |
| Fig 50 | Runtime Complexity (Phase 9) | Phase 9 Exp5 figure | fig50_exp05_runtime.png | §17.8 |
| Fig 51 | Feature Importance (Phase 9) | Phase 9 Exp6 figure | fig51_exp06_importance.png | §17.4 |
| Fig 52 | PCA After Multitask | Phase 9 Exp7 figure | fig52_exp07_pca_after.png | §17.5 |
| Fig 53 | PCA Before Multitask | Phase 9 Exp7 figure | fig53_exp07_pca_before.png | §17.5 |
| Fig 54 | Regime Errors (Phase 9) | Phase 9 Exp8 figure | fig54_exp08_regime.png | §17.6 |
| Fig 55 | Noise Robustness (Phase 9) | Phase 9 Exp9 figure | fig55_exp09_noise.png | §17.7 |

*Fig 27 covers Phase 8 audit; the section is §23 Reproducibility in addition to §16.*
