<div align="center">

<img src="assets/banner.svg" alt="Smart Buildings Statistics Project" width="100%"/>

<br/>

![Course](https://img.shields.io/badge/Course-SBEG209%20Biostatistics-6366F1?style=for-the-badge)
![University](https://img.shields.io/badge/Cairo%20University-Systems%20%26%20Biomedical%20Eng.-0F766E?style=for-the-badge)
![Team](https://img.shields.io/badge/Team-7-F59E0B?style=for-the-badge)

![Task 1](https://img.shields.io/badge/Task%201-Done-14B8A6?style=flat-square)
![Task 2](https://img.shields.io/badge/Task%202-Done-14B8A6?style=flat-square)
![Exact checks](https://img.shields.io/badge/Exact%20checks-84%2F84%20agree-22C55E?style=flat-square)
![Theory checks](https://img.shields.io/badge/Theory%20vs%20data-42%20recorded-F43F5E?style=flat-square)
![Model](https://img.shields.io/badge/ML%20model-Linear%20regression-6366F1?style=flat-square)
![Python](https://img.shields.io/badge/Python-pandas%20%C2%B7%20numpy%20%C2%B7%20scipy%20%C2%B7%20matplotlib-3776AB?style=flat-square&logo=python&logoColor=white)

<a href="https://colab.research.google.com/github/Jana-Hazem/smart-buildings-statistics-project/blob/main/notebooks/T2_Master_Notebook_LAST_ONE.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the Task 2 notebook in Colab"/>
</a>

**When do heavy penalties happen in a smart building, how long do they last, and can we forecast them?**

[🎯 Key results](#results) ·
[🗂️ Data](#data) ·
[🧪 Task 2](#task2) ·
[🧠 ML model](#ml-model) ·
[✅ Validation](#validation) ·
[▶️ Run it](#how-to-run) ·
[⚠️ Limits](#limitations)

</div>

---

## 📌 About the project

This is a team project for the statistics course **SBEG209 (Biostatistics)** at Cairo University. We work on the Kaggle competition data **NeurIPS 2026 Smart Buildings**: simulated buildings whose heating and cooling are run by a controller, and a *reward* that scores how well the controller did at every 5-minute step.

We turn the reward into a probability question. A step is a **heavy penalty (HP)** when `reward < -0.1`. Then we ask: how often does an HP happen, how long does it last, when does it happen, and what goes with it?

| | Task | Course material | Status |
|---|---|---|---|
| 🟦 | **Task 1** | Data understanding, preprocessing, Chapter 2 (probability) | ✅ Done |
| 🟩 | **Task 2** | Chapters 3, 4 (distributions), plus the parts of Chapters 5, 6 taught in lectures and tutorials | ✅ Done |
| 🟪 | **ML model** | Day-ahead forecast of heavy-penalty risk (chosen and specified, see below) | 🧭 Method chosen, training next |

<details>
<summary><b>🔭 Project pipeline (click to expand)</b></summary>

```mermaid
flowchart LR
    A["combined_runs.csv<br/>241,920 rows x 37 cols"]:::data --> B["Quality checks<br/>13 checks, 0 violations"]:::check
    B --> C["Events and tables<br/>OCC, HP, NOISY, COLD, HOT, WD<br/>spells, hb, rd"]:::build
    C --> D["Ch. 3<br/>Discrete"]:::ch
    C --> E["Ch. 4<br/>Continuous"]:::ch
    C --> F["Ch. 5<br/>Joint"]:::ch
    C --> G["Ch. 6<br/>Descriptive"]:::ch
    D --> H["Validation<br/>84 exact + 42 theory checks"]:::check
    E --> H
    F --> H
    G --> H
    H --> I["Insights"]:::insight
    I --> J["ML model<br/>Linear regression, day-ahead"]:::ml

    classDef data fill:#0F172A,stroke:#14B8A6,color:#ffffff,stroke-width:2px
    classDef check fill:#DCFCE7,stroke:#22C55E,color:#14532D,stroke-width:2px
    classDef build fill:#FEF3C7,stroke:#F59E0B,color:#78350F,stroke-width:2px
    classDef ch fill:#E0E7FF,stroke:#6366F1,color:#312E81,stroke-width:2px
    classDef insight fill:#FFE4E6,stroke:#F43F5E,color:#881337,stroke-width:2px
    classDef ml fill:#6366F1,stroke:#312E81,color:#ffffff,stroke-width:2px
```

</details>

---

<a id="results"></a>

## 🎯 Key results at a glance

| # | Finding | Number |
|---|---|---|
| 🟥 | Share of steps with a heavy penalty, **P(HP)** | **0.2007** (48,550 of 241,920 steps) |
| 🟧 | HP chance when people are **inside** vs **empty** | **0.503** vs **0.0205** (about **24.5 times** higher) |
| 🟨 | Penalties come in **streaks** | 7,018 streaks, mean **6.92** steps, longest **379**; **48.9 %** last a single step |
| 🟩 | After an HP step, the next step is HP with probability | **0.855** (after a non-HP step: **0.036**) |
| 🟦 | The classical rules (binomial, Poisson, geometric, exponential) | Real variances are **10 to 13 times** larger than the rules predict |
| 🟪 | Noisy vs clean controller | P(HP) = **0.2272** vs **0.1742** (**1.30 times** more) |
| ⬛ | Weekday vs weekend daily HP share | **0.273** vs **0.020** |
| 🟫 | The reward is an exact formula | `reward = 0.6·A − 0.2·B − 0.2·C` (largest difference **6.2e-06**) |

<p align="center">
  <img src="assets/figures/20_when_hp_happens.png" alt="When do heavy penalties happen" width="82%"/>
</p>

<table>
<tr>
<td width="50%" valign="top">

**Where the heavy-penalty steps are**

```mermaid
pie showData title Heavy-penalty steps by occupancy
    "Occupied steps" : 93.6
    "Empty steps" : 6.4
```

</td>
<td width="50%" valign="top">

**What an hour looks like (12 steps)**

```mermaid
pie showData title Hours by number of HP steps
    "0 HP steps" : 70.0
    "1 to 11 HP steps" : 18.4
    "All 12 HP steps" : 11.6
```

</td>
</tr>
</table>

> 💡 **The one-sentence story.** An hour is usually either completely fine or completely penalised, penalties cluster when the building is occupied on weekdays, and that dependence between neighbouring steps is exactly why the textbook probability rules for *independent* trials fail on consecutive steps but work on randomly picked ones.

---

<a id="data"></a>

## 🗂️ The data

| Item | Value |
|---|---|
| File | `combined_runs.csv` |
| Size | **241,920 rows × 37 columns** |
| Row | one **5-minute step** of one simulated building run |
| Runs | **60** = 6 buildings × 5 cities × 2 policies, each with **4,032 steps** (14 days) |
| Buildings | `building_train_1, 2, 4, 5, 7, 8` (30 to 85 zones, 2 to 4 floors, 3 to 9 AHUs) |
| Cities | Atlanta, Denver, Fairbanks, Phoenix, Singapore |
| Policies | `pid_water` (clean baseline), `noisy_pid_water` (noisy controller) |
| Quality | **13 checks, 0 violations**: no missing values, no duplicates, identical step structure in every run |
| Kept after cleaning | **all 241,920 rows**; 6 constant or redundant columns dropped, 6 derived columns added |

<details>
<summary><b>🏷️ Event columns used everywhere (click to expand)</b></summary>

| Column | Meaning | Rule |
|---|---|---|
| `OCC` | occupied step | `occupancy > 0` |
| `HP` | **heavy penalty** | `reward < -0.1` |
| `NOISY` | noisy controller | `policy == "noisy_pid_water"` |
| `COLD` / `HOT` | outside air below 10 °C / above 25 °C | `< 283.15 K` / `> 298.15 K` |
| `WD` | weekday | `dow < 5` |
| `hblock` | hour-block number (12 steps) | `step // 12` |

**Tables built from them**

| Table | One row is | Rows |
|---|---|---|
| `df` | a time step | 241,920 |
| `runs` | a run | 60 |
| `hb` | an hour-block (`X` = HP steps in the block, 0 to 12) | 20,160 |
| `rd` | a run-day | 840 |
| `spells` | a penalty streak (maximal run of consecutive HP steps) | 7,018 |

All four tables hold the same **48,550** HP steps (checked exactly).

</details>

<details>
<summary><b>🧭 Target features, training features and expected output</b></summary>

| Role | Feature | Used for |
|---|---|---|
| 🎯 **Target (regression)** | share of HP steps in a run-day (0 to 1) | the day-ahead forecast |
| 🎯 **Target (classification)** | high-risk day = share > 0.25 | the alert flag |
| 🧩 **Training feature** | daily mean, min, max of `outside_air_temp_K` | weather forecast for the day |
| 🧩 **Training feature** | daily average `occupancy` | planned occupancy |
| 🧩 **Training feature** | `WD` | calendar |
| 🧩 **Training feature** | `NOISY` | controller type, chosen in advance |
| 🧩 **Training feature** | `run_n_zones`, `run_n_floors` | building size |
| 🧩 **Training feature** | yesterday's share (same run) | already observed |
| 🚫 **Never used** | `reward`, every `rc_*` column, run-level summaries, same-day zone temperatures, identifiers | they reveal the answer (leakage) |
| 📤 **Expected output** | forecast share (0 to 1) and a yes/no high-risk flag for tomorrow | planning and alerts |

</details>

---

<a id="task2"></a>

## 🧪 Task 2: what we did

Every application in the notebook follows the same five parts: **question, variables and assumptions, rule and why it fits, calculation, interpretation**. Every important number is computed by two or three independent routes, and each check is labelled **exact** (routes must agree) or **model** (theory compared with data; a gap is a finding).

| Notebook section | Chapter | Applications |
|---|---|---|
| 4 | 🟦 Chapter 3: discrete random variables | PMF/CDF, discrete uniform, binomial, geometric and negative binomial, hypergeometric, Poisson |
| 5 | 🟩 Chapter 4: continuous random variables | PDF/CDF, continuous uniform, normal, normal approximations, exponential |
| 6 | 🟧 Chapter 5: joint distributions | joint/marginal/conditional pmf, covariance and correlation, conditional means, two more joint tables, simple linear regression |
| 7 | 🟥 Chapter 6: descriptive statistics | group summaries, scatter graphs and correlation |
| 8 | ✅ Validation | all checks in one table, where theory and data disagree, sensitivity, limitations |
| 9 | 🟪 Insights and ML plan | five insights, the prediction model plan, use in the competition |

### 🟦 Chapter 3: discrete random variables

<details>
<summary><b>4.1 PMF, CDF, mean and variance of X = HP steps in one hour</b></summary>

The shape is **U-like, not bell-like**: 70.0 % of the hours have no HP step and 11.6 % have all 12.

| Quantity | Value |
|---|---|
| P(X = 0), P(X = 12) | 0.7003, 0.1159 |
| Mean, variance, sd | 2.408, 18.985, 4.357 |
| P(X ≥ 10) | 0.159 (one hour in 6.3 is almost entirely penalised) |
| Same data in minutes, Y = 5X | mean 12.04, variance 474.6 |

<img src="assets/figures/01_pmf_cdf_hp_per_hour.png" alt="PMF and CDF" width="90%"/>

</details>

<details>
<summary><b>4.2 Discrete uniform: the hour of the day</b></summary>

Every clock hour holds exactly **10,080** steps, so f(h) = 1/24 = 0.0417, mean 11.5, variance 47.92. This comes from the *design* of the data (14 whole days), not from building behaviour.

<img src="assets/figures/02_discrete_uniform_hour.png" alt="Discrete uniform hour" width="70%"/>

</details>

<details>
<summary><b>4.3 Binomial: random picks work, consecutive steps do not</b></summary>

| | Mean | Variance | P(X ≥ 10) |
|---|---|---|---|
| Binomial(12, p) | 2.408 | **1.925** | 0.000005 |
| Real hour-blocks | 2.408 | **18.985** (9.9× larger) | **0.159** |

Reason: **P(HP | previous step HP) = 0.855** but **P(HP | previous step not HP) = 0.036**. The binomial needs independent trials with a constant p.

<img src="assets/figures/03_binomial_vs_real_hours.png" alt="Binomial vs real hours" width="90%"/>

</details>

<details>
<summary><b>4.4 Geometric and negative binomial</b></summary>

| Quantity | Theory | Real |
|---|---|---|
| Random picks to the 1st HP | mean 4.98 | agrees (exact) |
| Random picks to the 3rd HP | mean 14.95 | agrees (exact) |
| Streak length, P(L = 1) | 0.145 | **0.489** |
| Streak length, variance | 40.9 | **459.7** |
| Steps until the 3rd HP (from each hour-block start) | 14.95 | **195.09** |

Many one-step blips coexist with a few very long streaks (up to 379 steps), so the **memoryless** property does not hold.

<img src="assets/figures/04_geometric_streaks.png" alt="Geometric streaks" width="95%"/>

</details>

<details>
<summary><b>4.5 Hypergeometric: sampling 5 of the 60 runs without replacement</b></summary>

N = 60, K = 30 bad runs, n = 5. Mean 2.50, variance 1.165 (binomial would give 1.250, correction factor 0.9322). **P(Y ≥ 2) = 0.8234** (hypergeometric) against 0.8125 (binomial, with replacement). Formula, scipy and the full listing of 5,461,512 samples agree.

<img src="assets/figures/05_hypergeometric_runs.png" alt="Hypergeometric" width="60%"/>

</details>

<details>
<summary><b>4.6 Poisson: penalty streaks per run-day</b></summary>

| Quantity | Poisson | Real |
|---|---|---|
| Rate λ | 8.355 per day | 8.355 per day (7,018 streaks / 840 run-days) |
| Variance | 8.355 | **108.87** (ratio **13.0**) |
| P(Z = 0), one day | 0.00024 | **0.2845** |
| Rate on weekdays / weekends | | **11.06** / **1.59** |

The rate scales exactly to two days (16.71), but one rate for the whole file hides large differences between days and runs.

<img src="assets/figures/06_poisson_streak_starts.png" alt="Poisson streak starts" width="90%"/>

</details>

### 🟩 Chapter 4: continuous random variables

<details>
<summary><b>5.1 PDF, CDF, mean and variance (outside air temperature)</b></summary>

| Quantity | Value |
|---|---|
| P(X < 283.15 K) | 0.2832 (equals the share of `COLD` steps) |
| P(283.15 K ≤ X < 298.15 K) | 0.3232 |
| Mean, variance (data) | 290.060 K, 227.40 K² |
| Mean, variance (histogram) | 290.103 K, 227.76 K² (binning is an approximation) |
| P(X ≥ 283.15 K) | 0.7168 |
| P(X ≥ 283.15 K given X < 298.15 K) | 0.5330 |

The probability of an exact value is 0: the share in a bar around 290.06 K falls from 0.0568 to 0.00039 when the bar width goes from 2 K to 0.02 K.

<img src="assets/figures/07_outside_temp_histogram.png" alt="Histogram" width="90%"/>
<img src="assets/figures/08_cdf_and_pdf.png" alt="CDF and PDF" width="60%"/>

</details>

<details>
<summary><b>5.2 Continuous uniform: the time of day</b></summary>

f(t) = 1/24 per hour. P(T < 6) = **0.2500**, P(8 < T < 17) = **0.3750** (working hours hold 37.5 % of the steps). Mean 12.00 h, variance 48.00. It fits because every run covers whole days; it describes the clock, not the building.

<img src="assets/figures/09_continuous_uniform.png" alt="Continuous uniform" width="90%"/>

</details>

<details>
<summary><b>5.3 Normal and standard normal (mean zone temperature)</b></summary>

μ = 295.655 K, σ = 2.419 K.

| Interval | Empirical rule | Normal model | Real share |
|---|---|---|---|
| μ ± 1σ | ≈ 68 % | 0.6827 | **0.7617** |
| μ ± 2σ | ≈ 95 % | 0.9545 | 0.9385 |
| μ ± 3σ | ≈ 99.7 % | 0.9973 | 0.9942 |

P(X > 298.15 K): normal **0.1512**, data **0.0450**. The real temperature stops sharply near 298 K and has a long cold tail, so a symmetric bell puts too much probability on the warm side.

<img src="assets/figures/10_normal_model_vs_data.png" alt="Normal vs data" width="90%"/>

</details>

<details>
<summary><b>5.4 Normal approximation to the binomial, hypergeometric and Poisson</b></summary>

Conditions hold: np = 20.07, n(1 − p) = 79.93, n/N = 0.0004.

| Event | Normal (corrected) | Exact | Normal (no correction) |
|---|---|---|---|
| Binomial P(X > 25) | 0.0875 | 0.0903 | 0.1091 |
| Binomial P(X ≤ 15) | 0.1270 | 0.1250 | 0.1028 |
| Poisson P(Y ≥ 12) | 0.1383 | 0.1392 | 0.1036 |
| Poisson P(Y ≤ 5) | 0.1617 | 0.1609 | 0.1229 |

The continuity correction brings the approximation close to the exact value. The data differ (0.2821 for P(Y ≥ 12)) because of clustering, not because of the approximation.

<img src="assets/figures/11_normal_approx_binomial.png" alt="Normal approx binomial" width="48%"/>
<img src="assets/figures/12_normal_approx_poisson.png" alt="Normal approx Poisson" width="48%"/>

</details>

<details>
<summary><b>5.5 Exponential: waiting time between penalty streaks</b></summary>

6,959 gaps, λ = 0.453 starts per hour, mean gap 2.210 h (132.6 min).

| Quantity | Exponential | Data |
|---|---|---|
| P(X > 1.10 h) | 0.6065 | **0.1642** |
| P(1.10 h < X < 3.31 h) | 0.3834 | **0.0638** |
| Variance | 4.883 | **55.75** |
| Lack of memory check | 0.3935 | 0.1273 |

83.6 % of the gaps are shorter than 1.10 h (streaks arrive in bursts), while a few gaps are very long (longest **143.1 h**). One exponential curve cannot describe both.

<img src="assets/figures/13_exponential_gaps.png" alt="Exponential gaps" width="90%"/>

</details>

### 🟧 Chapter 5: joint distributions

<details>
<summary><b>6.1 and 6.2 Joint pmf and correlation of (OCC, HP)</b></summary>

| | no HP | HP | f_X |
|---|---|---|---|
| **empty** | 0.6137 | 0.0128 | 0.6265 |
| **occupied** | 0.1856 | 0.1878 | 0.3735 |
| **f_Y** | 0.7993 | 0.2007 | 1.0000 |

Independence would give P(OCC and HP) = 0.0750, the data give **0.1878**. Cov = **0.1129**, **ρ = 0.583** (moderate positive).

<img src="assets/figures/14_joint_pmf_occ_hp.png" alt="Joint pmf" width="60%"/>

</details>

<details>
<summary><b>6.3 Conditional mean of the reward</b></summary>

| | f_X | Mean reward | SD |
|---|---|---|---|
| empty | 0.6265 | **−0.0088** | 0.0314 |
| occupied | 0.3735 | **−0.1521** | 0.1547 |
| overall | 1.0000 | −0.0623 | n/a |

The occupied mean is **17.3 times** as negative. Weighting the two conditional means by their probabilities returns the overall mean exactly.

<img src="assets/figures/15_conditional_mean_reward.png" alt="Conditional means" width="55%"/>

</details>

<details>
<summary><b>6.4 Two more joint tables: (WD, OCC) and (NOISY, HP)</b></summary>

| Pair | Key probability | ρ | Reading |
|---|---|---|---|
| (WD, OCC) | occupied: **0.523** on weekdays, **0.0000** at weekends | 0.488 | structural: nobody is in at weekends |
| (NOISY, HP) | HP: **0.2272** noisy vs **0.1742** clean | 0.066 | clear in conditional probabilities, weak as a correlation |

<img src="assets/figures/16_wd_occ_and_noisy_hp.png" alt="Two joint tables" width="90%"/>

</details>

<details>
<summary><b>6.5 Simple linear regression of reward on occupancy</b></summary>

| Model | Intercept | Slope | r |
|---|---|---|---|
| reward on number of people | −0.0368 | −0.00143 (−0.0143 per 10 people) | −0.394 |
| reward on `OCC` (0/1) | −0.0088 | −0.1433 | −0.578 |

r² = 0.155. The two regression slopes (Y on X and X on Y) multiply to r², not to 1. With the 0/1 column, the intercept is the mean reward of empty steps and the slope is the difference of the two conditional means.

<img src="assets/figures/17_regression_reward_occupancy.png" alt="Regression" width="70%"/>

</details>

### 🟥 Chapter 6: descriptive statistics

<details>
<summary><b>7.1 Summaries by group</b></summary>

Overall mean reward **−0.0623**, sd **0.1198**.

| Group | Mean reward | SD |
|---|---|---|
| `pid_water` | −0.0581 | 0.1218 |
| `noisy_pid_water` | −0.0665 | 0.1177 |
| empty steps | −0.0088 | 0.0314 |
| occupied steps | −0.1521 | 0.1547 |
| Atlanta | −0.0398 | 0.0705 |
| Denver | −0.0400 | 0.0671 |
| Singapore | −0.0573 | 0.1001 |
| Phoenix | −0.0800 | 0.1331 |
| Fairbanks | **−0.0944** | 0.1795 |

<img src="assets/figures/18_group_means.png" alt="Group means" width="90%"/>

</details>

<details>
<summary><b>7.2 Scatter graphs and correlation with the reward</b></summary>

| Variable | r | Strength |
|---|---|---|
| `occupancy` | **−0.394** | moderate negative |
| `zone_temp_min_K` | 0.201 | weak positive |
| `zone_temp_max_K` | −0.147 | weak negative |
| `outside_air_temp_K` | 0.124 | weak positive |
| `zone_temp_mean_K` | 0.120 | weak positive |

Occupancy is the strongest straight-line link. 62.7 % of the steps sit at occupancy 0.

<img src="assets/figures/19_scatter_candidates.png" alt="Scatter graphs" width="95%"/>

</details>

---

## 🔬 Where the theory and the data disagree

These gaps are **findings, not errors**. The reason is the same each time: the steps of a run depend on each other.

| Check | Theory says | Data shows | Ratio |
|---|---|---|---|
| Binomial: variance of HP steps in one hour | 1.925 | 18.985 | 9.9× |
| Chance of HP right after an HP step | 0.2007 | 0.8555 | 4.3× |
| Geometric: P(streak length = 1) | 0.1446 | 0.4892 | 3.4× |
| Poisson: variance of streak starts per day | 8.355 | 108.869 | 13.0× |
| Normal: P(mean zone temperature above 25 °C) | 0.1512 | 0.0450 | 0.3× |
| Normal: share within one standard deviation | 0.6827 | 0.7617 | 1.1× |
| Exponential: P(gap between starts above t) | 0.6065 | 0.1642 | 0.3× |

<p align="center">
  <img src="assets/figures/22_theory_vs_data_variance.png" alt="Theory vs data variance" width="82%"/>
</p>

**Take-away.** Binomial, geometric and Poisson are right for steps or runs **picked at random**. They fail for the **ordered** steps of one run.

---

<a id="validation"></a>

## ✅ Validation

| Section | Exact checks | Theory vs data |
|---|---|---|
| 4 (Chapter 3) | 30 | 8 |
| 5 (Chapter 4) | 12 | 26 |
| 6 (Chapter 5) | 33 | 8 |
| 7 (Chapter 6) | 9 | 0 |
| **Total** | **84 of 84 agree** | **42 recorded** |

The largest gap between two exact routes is **1.9e-06** (tolerance 1e-5). A final self-check also confirms the main numbers (rows, HP steps, P(OCC), P(HP), reward mean and sd, r).

<details>
<summary><b>🎚️ Sensitivity of P(HP) to the cleaning choices</b></summary>

| Table | Rows | P(HP) |
|---|---|---|
| all data | 241,920 | **0.2007** |
| trim worst 1 % of rewards | 239,500 | 0.1926 |
| no Fairbanks | 193,536 | 0.1827 |
| `pid_water` only | 120,960 | 0.1742 |

P(HP) stays between 0.1742 and 0.2007. Removing Fairbanks or the noisy controller lowers it, so these two groups carry more heavy penalties.

</details>

---

## 💡 Five insights

1. 🟦 **Probability rules fit random picking, not consecutive steps.** For 12 steps in a row the binomial predicts a variance of 1.92 HP steps per hour; the real hours show 18.99.
2. 🟩 **Penalties come in streaks.** Mean length 6.92 steps, longest 379, and 48.9 % last a single step.
3. 🟧 **Occupancy dominates.** P(HP) is 0.503 when people are present and 0.0205 when the building is empty; r(reward, occupancy) = −0.394.
4. 🟥 **The reward is an exact formula** of three columns (`reward = 0.6·A − 0.2·B − 0.2·C`), so the `rc_normalized_*` columns can never be inputs of a prediction model.
5. 🟪 **The controller matters.** P(HP) is 0.2272 for the noisy controller and 0.1742 for the clean one.

---

<a id="ml-model"></a>

## 🧠 The ML model we chose

> **Linear regression (least squares, several inputs)** for a **day-ahead forecast** of heavy-penalty risk, with a **high-risk flag** derived from the same forecast.

### Why this model

| Reason | Detail |
|---|---|
| 📚 **Stays inside the course** | It is the least-squares line from Chapters 5 and 6 extended to several inputs: ŷ = b₀ + b₁x₁ + … + b_k x_k. Logistic regression is not in the course, so the flag is a threshold on the regression forecast. |
| 🔍 **Interpretable** | Each coefficient says how much the forecast share moves per unit of an input, which suits a facility team. |
| 🛡️ **Safe with few buildings** | Only 6 buildings and 840 run-days, so a simple model is less likely to memorise a few buildings. |
| ↩️ **Has a fallback** | If the several-input extension is not accepted, the plan falls back to the line with one input, yesterday's share. |

### Two outputs

| | Question | Target | Used by |
|---|---|---|---|
| 🟦 **Share forecast** | What share of tomorrow's steps will have a heavy penalty? | number between 0 and 1 (regression) | a facility team, to pre-adjust settings |
| 🟥 **High-risk flag** | Will tomorrow be a high-risk day? | share > **0.25** (yes or no) | a facility team, as an alert |

The unit is one **run-day**: **840** run-days (**600** weekdays, **240** weekend days) from 6 buildings, 288 steps each. The mean daily share is **0.2007** (= P(HP), as it must). It is **0.273** on weekdays and **0.020** at weekends, and **36.5 %** of the run-days are high-risk.

> ❓ **Why not predict the reward of a step from the same step?** Because the reward is an exact formula of three columns. That prediction would be circular: the simulator already computes it.

### Leakage rules

<details>
<summary><b>🚫 What must never be an input (click to expand)</b></summary>

| Do not use | Why |
|---|---|
| `reward` and every `rc_*` column on the predicted day | the reward is exactly `0.6·A − 0.2·B − 0.2·C`, so they are the target in disguise |
| `run_total_reward`, `run_mean_reward`, `run_score_abs_mean`, `run_avg_occupancy`, `run_avg_zone_temp_K` | whole-run averages that include the predicted day |
| same-day zone temperatures and any other same-day value | outcomes of the day, not known in advance |
| `run_id`, `step`, `timestamp`, `done`, `run_status`, `run_steps`, `run_size_mb`, `run_seconds` | identifiers let a model memorise runs; the rest are constants or bookkeeping |
| `city` | a label that will not exist for an unseen weather; description only |

**Checks before reporting any result**

- [ ] Every input has a sentence "known at … because …"
- [ ] No `rc_*` or run-level summary column appears in the input list
- [ ] Split by building, so no run, run-day or noisy and clean twin is shared between training and test
- [ ] Yesterday's share is shifted by one day inside each run
- [ ] Thresholds, means and scaling are computed from training buildings only
- [ ] A near-perfect score on unseen buildings is treated as a warning sign of leakage
- [ ] Baselines use the same split, rows and error measure as the regression

</details>

### How it is evaluated

```mermaid
flowchart LR
    A["6 buildings"]:::data --> B["Leave one building out<br/>6 folds"]:::split
    B --> C["Fit on 5 buildings"]:::fit
    C --> D["Test on the unseen building"]:::test
    D --> E["MAE of the forecast share<br/>accuracy, recall, precision of the flag"]:::metric
    E --> F["Report every building + the average<br/>weekdays only and all days"]:::metric

    classDef data fill:#0F172A,stroke:#14B8A6,color:#ffffff,stroke-width:2px
    classDef split fill:#FEF3C7,stroke:#F59E0B,color:#78350F,stroke-width:2px
    classDef fit fill:#E0E7FF,stroke:#6366F1,color:#312E81,stroke-width:2px
    classDef test fill:#FFE4E6,stroke:#F43F5E,color:#881337,stroke-width:2px
    classDef metric fill:#DCFCE7,stroke:#22C55E,color:#14532D,stroke-width:2px
```

A random split of days would leak, because the days of a run depend on each other. Leaving a whole building out shows how the forecast behaves on a building it has never seen.

### 🏁 Scores the model has to beat (computed now, no fitting needed)

Weekdays only, leave one building out, mean absolute error (MAE) of the forecast share:

| Test building | Test days | MAE, training mean | MAE, yesterday's share |
|---|---|---|---|
| building_train_1 | 100 | 0.2276 | 0.1040 |
| building_train_2 | 100 | 0.2124 | 0.1060 |
| building_train_4 | 100 | 0.1495 | 0.1002 |
| building_train_5 | 100 | 0.2011 | 0.1440 |
| building_train_7 | 100 | 0.1777 | 0.1375 |
| building_train_8 | 100 | 0.1705 | 0.1281 |
| **Average** | **600** | **0.1898** | **0.1200** |

<p align="center">
  <img src="assets/figures/21_baseline_mae.png" alt="Baseline MAE" width="82%"/>
</p>

- 🟡 **Yesterday's share is the guess to beat**: on weekdays its correlation with today's share is **r = 0.66**.
- 🔴 **For the flag**, the guess "never high-risk" is right on **63.5 %** of days, so the flag must also **find** the high-risk days (recall), not only avoid false alarms.

### 📊 Model results

| Model | MAE (weekdays, avg of 6 buildings) | Beats yesterday's share? |
|---|---|---|
| Training mean (baseline) | 0.1898 | n/a |
| Yesterday's share (baseline) | 0.1200 | n/a |
| **Linear regression (several inputs)** | _to be filled after training_ | _to be filled_ |

> The notebook specifies the model, the inputs, the split and the baselines, and **no regression has been fitted in Task 2**. The row above is filled in when the model is trained. Interpretation rule: if the regression beats yesterday's share on most test buildings, it is a useful forecast; if it only beats the training mean, the previous day dominates and the other inputs add little; if it does not beat the training mean, we report that honestly.

### 🏆 Use in the competition

| | |
|---|---|
| ✅ **What it is for** | Understanding and risk forecasting: a facility team could pre-adjust settings or schedule staff. |
| 🎯 **Penalty rate to beat** | A learned controller has to beat **0.1742**, the clean controller's P(HP). |
| ❌ **What it is not** | Not a controller and not a leaderboard entry. The competition scores a control policy on unseen buildings, and the data has no action or setpoint columns to learn one from. |
| 🚧 **Left out** | Same-step reward prediction (circular), energy cost, carbon, detecting the noisy controller, learning a controller or a building simulator. |

---

<a id="how-to-run"></a>

## ▶️ How to run

1. Open the notebook in Colab with the badge at the top, or open `notebooks/T2_Master_Notebook_LAST_ONE.ipynb`.
2. Run **Runtime → Restart session and run all**.
3. The notebook finds the data on its own, trying these sources in order:
   1. `combined_runs.csv` in the current Colab folder
   2. the GitHub copy (`data/raw/combined_runs.csv`, plain or `.gz`)
   3. the shared Drive folder `stats_project`
   4. an upload dialog
4. The first cells check the shape `(241920, 37)` and stop if it differs. The random seed is **42** and the raw data is never modified.

<details>
<summary><b>📁 Repository layout</b></summary>

```text
smart-buildings-statistics-project/
├── assets/            # banner and figures used in this README
│   └── figures/
├── Data/              # datasets
├── Docs/              # briefs and guides
├── Drafts/            # working drafts
├── Reports/           # reports and slides
├── notebooks/         # Task 1 and Task 2 notebooks
├── .gitignore
└── README.md
```

</details>

<details>
<summary><b>🤝 Collaboration rules</b></summary>

- Keep **one master notebook** and develop new sections in separate copies or branches, then merge. Do not edit the master concurrently.
- Keep the source CSV unchanged; every transformation must be reproducible in notebook code.
- The shared names (`df`, `runs`, `hb`, `rd`, `spells`, `OCC`, `HP`, `NOISY`, `COLD`, `HOT`, `WD`, `p_hp`) are used by every section.
- Slides and video are the work of all members, assembled at the end; the Task 2 presenter differs from the Task 1 presenter.

</details>

---

<a id="limitations"></a>

## ⚠️ Limitations

- **Linked time steps.** Consecutive steps depend on each other, so the 241,920 steps are not independent samples. The real sample sizes are **60 runs**, **840 run-days** and **6 buildings**.
- **Simulated data.** Numbers describe these simulated runs. No significance test is made and nothing is claimed about real buildings.
- **Our own thresholds.** The heavy-penalty line (reward < −0.1), the 5-minute step and the high-risk threshold (0.25) are choices. P(HP) moves between 0.1742 and 0.2007 under different cleaning.
- **Rules that fail.** Binomial, geometric and Poisson assume independence and fail on consecutive steps; normal and exponential match only roughly.
- **Correlation is not causation.** Associations are measured only as straight-line dependence.
- **Forecast inputs are idealised.** The simulation has no forecast error, so real use would do worse.

<details>
<summary><b>📖 Glossary</b></summary>

| Term | Meaning |
|---|---|
| **Reward** | Score of the controller at a step; never positive, near 0 is good |
| **HP** | Heavy-penalty step: `reward < -0.1` |
| **Streak (spell)** | Maximal run of consecutive HP steps in one run |
| **Hour-block** | 12 consecutive steps (one hour) |
| **Run-day** | One building run on one day (288 steps) |
| **Exact check** | Two or three independent routes must agree |
| **Theory check** | A theory compared with data; a gap is a finding |
| **Leakage** | An input that reveals the answer, so the score is falsely high |
| **MAE** | Mean absolute error of the forecast share |
| **Leave-one-building-out** | Each building is the unseen test building once |

</details>

---

<div align="center">

**Team 7 · SBEG209 Biostatistics · Cairo University**

Data: Kaggle NeurIPS 2026 Smart Buildings · Seed 42 · Task 2 complete

</div>
