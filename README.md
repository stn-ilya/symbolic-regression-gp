<div align="center">

# Symbolic Regression Using Genetic Programming (GP)

**Discovering Mathematical Relationships Through Evolutionary Computation**

*Artificial Intelligence Course Project — Group 1*

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](symbolic_regression_gp.ipynb)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Optimization-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![SymPy](https://img.shields.io/badge/SymPy-Symbolic%20Math-3B5526)](https://www.sympy.org/)
[![Presentation](https://img.shields.io/badge/Slides-PDF%20(30%20Pages)-EC1C24?logo=adobeacrobatreader&logoColor=white)](presentation/Symbolic_Regression_GP_Presentation.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<br />

<img src="assets/final_discovered_expression.png" alt="Final discovered symbolic regression expression fitting the hidden target function" width="85%" />

*The GP-evolved symbolic expression matches the hidden target function $f(x) = 2.5x^2 - 1.3x + 0.7$ with $R^2 = 0.998145$ and $\text{MSE} = 0.096876$ on a held-out test set.*

</div>

---

## Table of Contents

- [Overview](#overview)
- [Traditional vs. Symbolic Regression](#traditional-vs-symbolic-regression)
- [Genetic Algorithm vs. Genetic Programming](#genetic-algorithm-vs-genetic-programming)
- [GP Architecture & Workflow](#gp-architecture--workflow)
- [Key Features](#key-features)
- [Dataset & Experimental Setup](#dataset--experimental-setup)
- [Results & Visualizations](#results--visualizations)
  - [Leakage-Free Final Experiment (Section 29)](#leakage-free-final-experiment-section-29)
  - [Initial Evolution & Refinement (Sections 11–26)](#initial-evolution--refinement-sections-1126)
  - [Diagnostics & Supporting Plots](#diagnostics--supporting-plots)
- [Notebook Roadmap](#notebook-roadmap)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Presentation Slides](#presentation-slides)
- [Challenges & Limitations](#challenges--limitations)
- [Team Members](#team-members)
- [References](#references)
- [معرفی پروژه (فارسی)](#معرفی-پروژه-فارسی)

---

## Overview

This repository contains a **from-scratch implementation of Genetic Programming (GP) for Symbolic Regression** in Python, developed for our **Artificial Intelligence** university course (Group 1). Unlike traditional regression methods that only optimize coefficients inside a predefined equation template, Symbolic Regression searches directly over the space of mathematical expressions represented as hierarchical **expression trees**.

Along with a comprehensive, step-by-step [Jupyter Notebook](symbolic_regression_gp.ipynb) covering 29 structured sections—from tree data structures and protected evaluation to memetic constant optimization, adaptive mutation, and a leakage-free multi-run benchmark—this repository includes the full 30-slide [presentation deck (PDF)](presentation/Symbolic_Regression_GP_Presentation.pdf).

---

## Traditional vs. Symbolic Regression

| Feature | Traditional Regression | Symbolic Regression |
| :--- | :--- | :--- |
| **Model Structure** | Usually predefined (e.g., $y = ax + b$) | Discovered automatically ($y = ?$) |
| **Parameters** | Estimated | Also estimated / refined |
| **Structural Search** | Limited or predefined | Central part of the task |
| **Computational Cost** | Often lower | Can be higher |
| **Output** | Fitted model with fixed template | Interpretable mathematical expression |

---

## Genetic Algorithm vs. Genetic Programming

| Feature | Genetic Algorithm (GA) | Genetic Programming (GP) |
| :--- | :--- | :--- |
| **Representation** | Usually strings or fixed-length vectors | Expression trees |
| **Evolving Unit** | Encoded candidate solution | Program or mathematical expression |
| **Main Goal** | Optimize parameters / solution | Evolve program structures |
| **Crossover** | Exchange encoded segments | Exchange subtrees |
| **Mutation** | Modify encoded elements | Modify nodes or replace subtrees |

---

## GP Architecture & Workflow

```mermaid
flowchart TD
    A["Generate Initial Population<br/>(Ramped Half-and-Half: Full + Grow)"] --> B["Evaluate Fitness<br/>MSE + λ × Node Count (Protected Ops)"]
    B --> C{"Stopping Condition?<br/>(Max Generations / Patience)"}
    C -- No --> D["Preserve Elites<br/>(Top-k Cloning)"]
    D --> E["Tournament Selection<br/>(Select Parents)"]
    E --> F["Subtree Crossover<br/>(Depth-Bounded)"]
    F --> G["Subtree Mutation<br/>(Adaptive Rate on Low Diversity)"]
    G --> H["Build Next Generation<br/>(Depth & Node Limits)"]
    H --> B
    C -- Yes --> I["Memetic Constant Refinement<br/>(scipy.optimize.least_squares)"]
    I --> J["Model Selection on Validation Set"]
    J --> K["Single Final Evaluation on Test Set<br/>+ SymPy Algebraic Simplification"]
```

---

## Key Features

Every core component of the GP engine is implemented cleanly from scratch without relying on black-box GP libraries:

- **Expression Tree Structure** — `Node` dataclass supporting `clone()`, `depth()`, `count_nodes()`, `count_terminals()`, readable infix conversion (`to_expression()`), and tree visualization.
- **Protected Operators** — Safe `+`, `-`, `*`, and protected division ($\epsilon = 10^{-8}$) with NaN/Inf sanitization and output clipping to $[-10^6, 10^6]$ to prevent numerical blow-up.
- **Diverse Initialization** — `Full`, `Grow`, and **Ramped Half-and-Half** tree generators across depths `1..4`.
- **Parsimony-Regularized Fitness** — Minimizes $\text{Fitness} = \text{MSE} + \lambda \cdot \text{Nodes}$ to balance prediction accuracy against tree bloat.
- **Evolutionary Operators** —
  - **Tournament Selection** ($k = 3$)
  - **Subtree Crossover** with path-based replacement and parent immutability
  - **Subtree Mutation** respecting remaining depth budgets
  - **Elitism** preserving top individuals unchanged across generations
- **Early Stopping & Logging** — Tracks best/mean/worst fitness, standard deviation, tree depth/complexity, unique structure count, diversity ratio, and elapsed runtime per generation.
- **Adaptive Mutation Rate** — Automatically boosts mutation rate when population structural diversity drops below a threshold.
- **Memetic Constant Optimization** — Refines numeric constants inside evolved trees using bounded nonlinear least squares (`scipy.optimize.least_squares`).
- **Robustness & Diagnostics** — Multi-seed stability checks, mutation/crossover sweeps, residual analysis, train/validation/test generalization gap checks, and baseline comparisons.
- **Symbolic Simplification** — Converts the winning GP expression tree into a simplified algebraic form with `SymPy`.

---

## Dataset & Experimental Setup

A noisy synthetic dataset is generated from a hidden quadratic target function:

$$f(x) = 2.5x^2 - 1.3x + 0.7, \qquad y = f(x) + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0,\; 0.35^2)$$

| Parameter | Value |
| :--- | :--- |
| **Total Samples ($N$)** | `500` |
| **Input Domain ($x$)** | Uniform in `[-3.0, 3.0]` |
| **Gaussian Noise ($\sigma$)** | `0.35` |
| **Data Split** | `300` Train (60%) / `100` Validation (20%) / `100` Test (20%) |
| **Function Set ($F$)** | `{+, -, *, /}` (protected division) |
| **Terminal Set ($T$)** | `{x}` and numeric constants in `[-5.0, 5.0]` |

<div align="center">
  <img src="assets/dataset_splits.png" alt="Synthetic dataset splits and hidden target function" width="75%" />
</div>

---

## Results & Visualizations

### Leakage-Free Final Experiment (Section 29)

On an independent fresh dataset (`FINAL_SEED = 20261206`), the test set was strictly reserved until the very last evaluation cell.

**Configuration:** `population_size = 40`, `generations = 55`, `elite_size = 3`, `tournament_size = 3`, `crossover_rate = 0.85`, `mutation_rate = 0.16` (boosted `1.7×` up to `0.45` when diversity `< 0.25`), `max_depth = 6`, `max_nodes = 63`, `parsimony_coefficient = 0.0005`, `patience = 14`, across 3 independent seeds (`101, 202, 303`) followed by memetic constant refinement (`max_nfev = 250`).

- **Selected Run:** Run 3 (`seed = 303`) — Train MSE: `0.095309`, Validation MSE: `0.124216`
- **Raw Evolved Expression (21 nodes, depth 6):**
  ```text
  ((x * x) + (x + ((0.6763 + (x * x)) + ((x / -0.4367) - (x / (-1.973 / x))))))
  ```
- **SymPy Simplified Form (away from protected-division singularities):**
  $$2.50694\,(x^2 - 0.514613x + 0.269756) \;\approx\; 2.50694x^2 - 1.29010x + 0.67626$$
- **Hidden True Target:**
  $$2.5x^2 - 1.3x + 0.7$$

**Reserved Test Set Comparison:**

| Model | MSE | RMSE | MAE | $R^2$ | Nodes | Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Genetic Programming (Selected)** | **0.096876** | **0.311250** | **0.252024** | **0.998145** | 21 | 6 |
| Polynomial Regression (degree 2) | 0.096876 | 0.311250 | 0.252024 | 0.998145 | — | — |
| Known Target Function *(noise floor reference)* | 0.095205 | 0.308553 | 0.252726 | 0.998177 | — | — |

<div align="center">
  <img src="assets/convergence_and_diversity.png" alt="Training convergence and population diversity across 3 independent runs" width="90%" />
</div>

*Training MSE convergence and structural diversity ratio across the three independent GP runs in Section 29.*

---

### Initial Evolution & Refinement (Sections 11–26)

From the step-by-step teaching pipeline (`population_size = 30`, `generations = 40`, `early_stopping_patience = 12`, stopped at generation 20):

| Stage / Model | Train MSE | Validation MSE | Test MSE | Test RMSE | Test MAE | Test $R^2$ | Nodes | Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GP (before constant refinement) | 0.603363 | 0.662345 | 0.600551 | 0.774952 | 0.653842 | 0.987195 | 13 | 6 |
| **GP (after constant refinement)** | **0.583462** | **0.622696** | **0.576505** | **0.759279** | **0.633996** | **0.987708** | 13 | 6 |
| Training-Mean Baseline | — | — | 46.901424 | 6.848461 | 5.905745 | -0.000004 | — | — |
| Polynomial Regression (degree 2) | — | — | 0.130833 | 0.361708 | 0.291482 | 0.997210 | — | — |
| Known Target *(reference)* | — | — | 0.132405 | 0.363874 | 0.293328 | 0.997177 | — | — |

Refined tree: `((x * ((((2.78 - 0.1489) / x) * x) * x)) - x)` (generalization gap `Test - Train = -0.006957`).

---

### Diagnostics & Supporting Plots

| Constant Optimization Effect | Initial Population Distribution |
| :---: | :---: |
| <img src="assets/constant_optimization.png" alt="Effect of constant optimization" width="100%" /> | <img src="assets/initial_population_stats.png" alt="Initial population depth and node counts" width="100%" /> |
| **Test Set: Actual vs. Predicted** | **Residual Analysis** |
| <img src="assets/actual_vs_predicted.png" alt="Actual vs predicted values on test set" width="82%" /> | <img src="assets/residuals_analysis.png" alt="Residual distribution and scatter plot" width="100%" /> |

---

## Notebook Roadmap

The notebook [`symbolic_regression_gp.ipynb`](symbolic_regression_gp.ipynb) is structured into 30 progressive sections (Sections 0–29):

| Sections | Topic |
| :--- | :--- |
| **0 – 1** | Libraries, configuration, and synthetic dataset generation (train/val/test split) |
| **2 – 3** | Expression tree `Node` class, visualization, clone check, and protected evaluation |
| **4 – 5** | Initial population (`Full`, `Grow`, `Ramped Half-and-Half`) and parsimony-regularized MSE fitness |
| **6 – 8** | Tournament selection, subtree crossover, and depth-safe subtree mutation |
| **9 – 10** | Nonlinear least-squares constant optimization, elitism, depth control, and bloat prevention |
| **11 – 12** | Main GP evolutionary loop, early stopping, convergence curves, and initial evaluation |
| **13 – 14** | Robustness (multi-seed), mutation rate sensitivity, memetic refinement, diversity & adaptive mutation |
| **15 – 24** | Convergence/individual analysis, final constant tuning, model comparison, parameter sweeps & complexity |
| **25 – 28** | Limitations, final visualization, presentation & defense preparation |
| **29** | Complete leakage-free end-to-end experiment with multi-run selection and SymPy simplification |

---

## Repository Structure

```text
symbolic-regression-gp/
├── assets/
│   ├── actual_vs_predicted.png
│   ├── constant_optimization.png
│   ├── convergence_and_diversity.png
│   ├── dataset_splits.png
│   ├── final_discovered_expression.png
│   ├── initial_population_stats.png
│   ├── residuals_analysis.png
│   └── subtree_crossover.png
├── presentation/
│   └── Symbolic_Regression_GP_Presentation.pdf
├── symbolic_regression_gp.ipynb
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/stn-ilya/symbolic-regression-gp.git
cd symbolic-regression-gp

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open the Jupyter Notebook
jupyter notebook symbolic_regression_gp.ipynb
```

---

## Presentation Slides

The full 30-slide presentation deck is available at [`presentation/Symbolic_Regression_GP_Presentation.pdf`](presentation/Symbolic_Regression_GP_Presentation.pdf) and covers:

1. Introduction to Regression & Mathematical Modeling
2. Symbolic Regression vs. Traditional Regression
3. Evolutionary Algorithms & GA vs. GP
4. GP Structure, Expression Trees, Function/Terminal Sets & Operators
5. Step-by-Step Worked Mathematical Example ($f(x) = 2x + 1$)
6. Applications, Advantages, Challenges & Limitations
7. Key Takeaways & References

---

## Challenges & Limitations

| Challenge | Description | Mitigation Used |
| :--- | :--- | :--- |
| **Overfitting** | Excessive adaptation to noisy training data | Separate validation/test splits |
| **Bloat** | Unnecessary growth of expression trees | Max depth/node limits + parsimony penalty |
| **Computational Cost** | Evaluating many candidate trees across generations | Vectorized NumPy evaluation + early stopping |
| **Premature Convergence** | Loss of structural diversity | Ramped Half-and-Half + adaptive mutation |
| **Large Search Space** | Combinatorial explosion of candidate expressions | Guided evolutionary search + constant tuning |
| **Parameter Sensitivity** | Results vary with rates and random seeds | Multi-seed experiments + hyperparameter sweeps |

---

## Team Members

**Artificial Intelligence — Group 1**

- **Ilya Sotoudeh Nia** *(Presenter)* — [@stn-ilya](https://github.com/stn-ilya)
- **Parsa Lahooti** *(Presenter)*
- **Ali Barzabadi Farahani**
- **Ali Esmaeili**

---

## References

1. Koza, J. R. (1992). *Genetic Programming: On the Programming of Computers by Means of Natural Selection*. MIT Press.
2. Poli, R., Langdon, W. B., & McPhee, N. F. (2008). *A Field Guide to Genetic Programming*.
3. Schmidt, M., & Lipson, H. (2009). Distilling Free-Form Natural Laws from Experimental Data. *Science*, 324(5923), 81–85.
4. McConaghy, T. (2011). FFX: Fast, Scalable, Deterministic Symbolic Regression Technology.

---

## معرفی پروژه (فارسی)

<div dir="rtl" align="right">

این مخزن شامل پیاده‌سازی کامل **رگرسیون نمادین با روش برنامه‌نویسی ژنتیک (Genetic Programming)** برای پروژه درس **هوش مصنوعی** (گروه ۱) است. تمام بخش‌های اصلی الگوریتم—شامل ساختار درخت عبارت، عملگرهای محافظت‌شده، تولید جمعیت اولیه با روش Ramped Half-and-Half، تابع برازندگی با جریمه پیچیدگی (Parsimony Pressure)، انتخاب تورنمنت، تقاطع و جهش زیر‌درختی، نخبه‌گرایی، نرخ جهش تطبیقی و بهینه‌سازی ثابت‌های عددی با روش کمترین مربعات غیرخطی—به‌صورت مرحله‌به‌مرحله در [`symbolic_regression_gp.ipynb`](symbolic_regression_gp.ipynb) پیاده‌سازی شده‌اند.

**نتیجه کلیدی (آزمایش نهایی بدون نشت داده — بخش ۲۹):**
- تابع هدف پنهان: `f(x) = 2.5x² - 1.3x + 0.7` (با نویز گوسی `σ = 0.35`)
- عبارت ساده‌شده کشف‌شده توسط GP (با `SymPy`): `2.50694x² - 1.29010x + 0.67626`
- خطای روی داده تست رزروشده: **`MSE = 0.096876`** و **`R² = 0.998145`** (هم‌سطح رگرسیون چندجمله‌ای درجه ۲ و بسیار نزدیک به کف نویز تابع واقعی با `MSE = 0.095205`)

فایل ارائه کامل (۳۰ اسلاید) نیز در مسیر [`presentation/Symbolic_Regression_GP_Presentation.pdf`](presentation/Symbolic_Regression_GP_Presentation.pdf) قرار دارد.

</div>

---

<div align="center">
  <sub>Licensed under the <a href="LICENSE">MIT License</a>.</sub>
</div>
