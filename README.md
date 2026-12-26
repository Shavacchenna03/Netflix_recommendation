# Netflix Recommendation Research Lab

**A dual-paradigm recommender research notebook on MovieLens 1M comparing preference-based collaborative filtering (Truncated SVD) against incremental causal uplift modeling (T-Learner).**

![Python](https://img.shields.io/badge/Python-3.11.4-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Code.ipynb-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0.6-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.4.6-013243?logo=numpy&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%201M-EA580C)
![Type](https://img.shields.io/badge/Status-Academic%20Research%20Lab-7C3AED)

> **Terminology note:** This is an academic research lab inspired by Netflix-style recommendation architectures using the public **MovieLens 1M** benchmark. It does **not** reproduce Netflix's proprietary production algorithm, live streaming stack, or real A/B experimentation logs.

---

## Table of Contents

- [What and Why](#what-and-why)
- [Design Philosophy](#design-philosophy)
- [Features](#features)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
  - [Main Workflow Flowchart](#main-workflow-flowchart)
  - [Request Sequence — User 1861 (Part 2)](#request-sequence--user-1861-part-2)
  - [Data Model & Artifacts](#data-model--artifacts)
- [Verified Results](#verified-results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Running](#setup--running)
- [Usage Examples](#usage-examples)
- [Roadmap](#roadmap)
- [Limitations & Notes](#limitations--notes)
- [Contributing](#contributing)
- [License & Dataset Citation](#license--dataset-citation)

---

## What and Why

Conventional recommenders optimize **observational preference**:

> *"Given past ratings, which unseen movies is a user most likely to like?"*

That often surfaces blockbuster titles a user would watch anyway. While precision metrics look strong, the **incremental effect** of showing that recommendation can be small.

This project implements both paradigms side-by-side in [`Code.ipynb`](Code.ipynb) (accompanied by the theory and viva reference [`Guide.md`](Guide.md)):

1. **Part 1 — Netflix-Style Baseline Recommendation**
   - **Collaborative filtering (`TruncatedSVD`, `k = 20`)** over an 80/20 stratified user-item rating matrix to rank unseen movies by predicted preference score.
   - **Content-based similarity** via multi-hot genre vectors (`MultiLabelBinarizer`) and pairwise cosine similarity for "More Like This" title queries.
2. **Part 2 — Proposed Causal AI + Uplift Recommendation**
   - **Two-model T-Learner** (`StandardScaler` + `LogisticRegression` for control `W = 0` and treatment `W = 1`) trained over simulated randomized exposure on top-25 SVD candidates.
   - Ranks movies by estimated **Conditional Average Treatment Effect (uplift)**: `τ̂(X) = μ̂₁(X) − μ̂₀(X)`, separating movies promoted *because* of the recommendation from organic favorites.

---

## Design Philosophy

- **Controlled, fair comparison:** Both SVD and Uplift policies rank from the **exact same top-25 unseen candidate pool** per user and emit **identical top-10 lists**.
- **No user leakage:** Part 1 stratifies ratings by `UserID`; Part 2 splits disjoint user cohorts (`1,600` train / `400` evaluation) before feature attachment and model training.
- **No evaluation leakage:** Recommendations are produced strictly from `svd_score` and predicted `uplift`. Simulator ground-truth outcomes (`true_p1 − true_p0`) are joined **post-hoc only** during evaluation.
- **Reproducible by default:** `RANDOM_SEED = 42` is fixed globally and passed to splits, SVD, and logistic regression solvers.
- **Graceful input handling:** Lookup helpers validate positive integer limits and missing IDs/titles with readable messages instead of crashing.
- **Honest scope:** Because MovieLens 1M is purely observational, causal exposure and potential outcomes are explicitly **simulated** rather than claimed as live A/B results.

---

## Features

| Feature | Status | Evidence in Repo |
| :--- | :---: | :--- |
| MovieLens 1M ingestion (`ratings.dat`, `movies.dat`, `::` delimiter, `latin-1`) | **Working** | `Code.ipynb` Cell 2 |
| Sparsity analysis (`95.53%`) & 80/20 `UserID`-stratified train/test split | **Working** | `Code.ipynb` Cell 3 |
| `TruncatedSVD` (`k = 20`) latent factor decomposition & score reconstruction | **Working** | `Code.ipynb` Cell 4 |
| Validated personalized recommender `recommend_movies(user_id, n=10)` | **Working** | `Code.ipynb` Cells 5–6 |
| Multi-hot genre cosine similarity `get_similar_movies(title_query, top_n=5)` with article/token fallback | **Working** | `Code.ipynb` Cell 7 |
| Baseline evaluation (`RMSE`, `Precision@5/10`, `Recall@5/10`) | **Working** | `Code.ipynb` Cell 8 |
| Disjoint user split, top-25 candidate pooling & 8 pre-treatment features | **Working** | `Code.ipynb` Cell 9 |
| Randomized treatment (`W ~ Bern(0.5)`) & logistic potential outcomes simulator | **Working** | `Code.ipynb` Cell 10 |
| T-Learner (`StandardScaler` + `LogisticRegression` × 2) & uplift scoring | **Working** | `Code.ipynb` Cell 11 |
| User 1861 side-by-side demo table & dual-axis comparison chart | **Working** | `Code.ipynb` Cells 12–13 |
| Post-hoc counterfactual scorecard & 2×2 Matplotlib diagnostic dashboard | **Working** | `Code.ipynb` Cells 14–16 |
| Theory, math & viva voce guide | **Working** | `Guide.md` (with minor stale prose metrics — see [Limitations](#limitations--notes)) |
| Full-cohort causal evaluation (all `6,040` users) | **Partial** | `Code.ipynb` Cell 9 slices to the first `2,000` users |
| User demographic features (`users.dat`) | **Partial** | `Neflix-Recommendation/users.dat` is included in repo, not loaded in `Code.ipynb` |
| Dependency manifest (`requirements.txt` / `pyproject.toml`) | **Planned** | Not present in repo |
| Automated unit/integration test suite | **Planned** | Manual boundary checks exist inside Cells 6–7 only |
| Real-time policy router, Web UI / REST API & live A/B feedback logs | **Planned** | Shown dashed in architecture diagram; not implemented |

---

## Architecture

> **Diagram color legend (consistent across all diagrams):**
> **Blue** = Interface · **Green** = Backend / Pipeline · **Purple** = AI / Logic · **Orange** = Data · **Grey** = External Services · **Dashed border** = Planned

![Netflix Recommendation Research Lab Architecture](docs/assets/architecture.svg)

Every solid box corresponds to code in [`Code.ipynb`](Code.ipynb) or data files in `Neflix-Recommendation/`. Dashed components (`Web UI / REST API`, `Online Policy Router`, and live `A/B Logs`) are architectural extensions planned beyond this notebook.

---

## How It Works

### Main Workflow Flowchart

End-to-end execution of [`Code.ipynb`](Code.ipynb), including input-validation branches and the Part 1 vs. Part 2 ranking decision.

```mermaid
flowchart TD
    A["MovieLens 1M (.dat)<br/>ratings &amp; movies"] --> B["80/20 Split &amp; Matrix<br/>6,040 × 3,679 (seed=42)"]
    A --> C["Genre Similarity<br/>MultiLabelBinarizer + Cosine"]
    B --> D["TruncatedSVD (k=20)<br/>Predicted Preference Matrix"]

    C --> E{"Title query<br/>valid &amp; found?"}
    E -->|No| F["Print message,<br/>return None"]
    E -->|Yes| G["Top-N Similar Movies<br/>(Part 1 Content Demo)"]

    D --> H["Top-25 Candidate Pool<br/>&amp; 8 Features (2,000 users)"]
    H --> I{"Ranking policy?"}
    I -->|"SVD Baseline"| J["Rank by svd_score<br/>(User 42 &amp; Policy Eval)"]
    I -->|"Causal Uplift"| K["Simulate W, Y → T-Learner<br/>Rank by uplift = μ₁ − μ₀"]

    J --> L["Scorecards &amp;<br/>Matplotlib Charts"]
    K --> L

    classDef iface fill:#DBEAFE,stroke:#2563EB,stroke-width:1.8px,color:#1E3A8A
    classDef backend fill:#DCFCE7,stroke:#16A34A,stroke-width:1.8px,color:#14532D
    classDef logic fill:#F3E8FF,stroke:#7C3AED,stroke-width:1.8px,color:#4C1D95
    classDef data fill:#FFEDD5,stroke:#EA580C,stroke-width:1.8px,color:#7C2D12

    class A,B data
    class C,D,K logic
    class E,I,H backend
    class F,G,J,L iface
```

### Request Sequence — User 1861 (Part 2)

Traces one real held-out recommendation request from `Code.ipynb` Cell 12 and its post-hoc verification in Cell 14.

```mermaid
sequenceDiagram
    autonumber
    actor U as Notebook Cell (User 1861)
    participant P as Feature Pipeline
    participant M0 as Model 0 (Control)
    participant M1 as Model 1 (Treatment)
    participant E as Post-Hoc Evaluator
    participant D as Simulator (DGP)

    rect rgb(219, 234, 254)
        Note over U,P: Phase 1 — Candidate Retrieval (Data / Backend)
        U->>P: Request top-25 unseen SVD candidates (User 1861)
        P-->>U: 25 candidates + 8 pre-treatment features (X)
    end

    rect rgb(243, 232, 255)
        Note over P,M1: Phase 2 — Counterfactual Scoring (AI / Logic)
        P->>M0: predict_proba(X) for W = 0
        M0-->>P: Organic response mu0 (μ₀)
        P->>M1: predict_proba(X) for W = 1
        M1-->>P: Treated response mu1 (μ₁)
        P-->>U: Estimated uplift = mu1 − mu0
    end

    rect rgb(220, 252, 231)
        Note over U,D: Phase 3 — Ranking &amp; Post-Hoc Check (No Leakage)
        U->>E: Submit SVD Top-10 &amp; Uplift Top-10 (no truth used)
        E->>D: Join true_eval_df (p₁ − p₀) strictly after ranking
        D-->>E: True simulated uplift per candidate
        E-->>U: Scorecard &amp; dual-axis chart (Cell 13 / Cell 16)
    end
```

### Data Model & Artifacts

In-memory tables and raw files connected across `Code.ipynb`. Dashed boxes indicate files present on disk that are not loaded by the notebook.

```mermaid
flowchart LR
    R["ratings.dat<br/>UserID · MovieID<br/>Rating · Timestamp"] --> UI["user_item_matrix<br/>6,040 × 3,679<br/>(zero-imputed)"]
    M["movies.dat<br/>MovieID · Title<br/>Genres"] --> GM["genre_matrix<br/>3,883 × 18"]
    U["users.dat<br/>Demographics<br/>(unused in code)"]

    UI --> PD["predicted_df<br/>6,040 × 3,679<br/>(SVD k=20)"]
    PD --> TR["train_feat_df<br/>40,000 × (8 feats + W, Y)"]
    PD --> EV["eval_feat_df<br/>10,000 × (8 feats +<br/>mu0, mu1, uplift)"]
    M --> TR
    M --> EV

    TR --> TL["T-Learner<br/>model_control<br/>model_treatment"]
    TL --> EV
    EV --> TE["true_eval_df<br/>Post-hoc join:<br/>true_p0 · true_p1 · true_uplift"]

    classDef data fill:#FFEDD5,stroke:#EA580C,stroke-width:1.8px,color:#7C2D12
    classDef logic fill:#F3E8FF,stroke:#7C3AED,stroke-width:1.8px,color:#4C1D95
    classDef backend fill:#DCFCE7,stroke:#16A34A,stroke-width:1.8px,color:#14532D
    classDef unused fill:#F3F4F6,stroke:#6B7280,stroke-width:1.5px,stroke-dasharray:5 4,color:#374151

    class R,M,UI,PD,TR,EV data
    class GM,TL logic
    class TE backend
    class U unused
```

> **Color key:** Orange = Data · Purple = AI / Logic · Green = Backend / Pipeline · Blue = Interface · Grey dashed = Unused / External.

---

## Verified Results

All numbers below come directly from the **actual executed outputs** of [`Code.ipynb`](Code.ipynb) (re-verified end-to-end on Python 3.11.4, pandas 3.0.6, NumPy 2.4.6, scikit-learn 1.9.0, Matplotlib 3.11.2).

### Part 1 — Dataset & Baseline SVD Evaluation (Cell 3, Cell 4, Cell 8)

| Metric / Parameter | Executed Value |
| :--- | :---: |
| Unique users | `6,040` |
| Unique movies rated (catalog in `movies.dat`) | `3,706` (`3,883` metadata rows) |
| Total ratings (`80%` train / `20%` test) | `1,000,209` (`800,167` / `200,042`) |
| Interaction matrix shape & sparsity | `6,040 × 3,679` (`95.53%` sparse) |
| SVD components (`k`) & explained variance ratio sum | `20` (`0.2703` / `27.03%`) |
| **RMSE** (lower is better; affected by zero-imputation) | **`2.7006`** |
| **Precision@5** / **Recall@5** (`Rating >= 4`) | **`0.3425`** / **`0.1252`** |
| **Precision@10** / **Recall@10** (`Rating >= 4`) | **`0.2832`** / **`0.1957`** |

### Part 2 — Policy Comparison Scorecard (400 Held-Out Users, Cell 14–15)

| Metric | SVD Baseline | Proposed Uplift | Difference / Note |
| :--- | :---: | :---: | :--- |
| **Precision@10** | `0.2775` | `0.2725` | `−0.0050` (`−1.8%` relative) |
| **Recall@10** | `0.1966` | `0.1933` | `−0.0033` (retains `98.3%` of baseline) |
| **Mean Predicted Treatment Response (`μ̂₁`)** | `0.5220` | `0.5042` | Gross engagement under exposure |
| **Mean Estimated Uplift@10 (`τ̂`)** | `0.1467` | **`0.1538`** | **`+4.8%` relative gain** |
| **Mean True Simulated Uplift@10 (`p₁ − p₀`)** | `0.1480` | **`0.1576`** | **`+6.5%` relative gain** |
| **Catalog Coverage** | `10.20%` | **`11.12%`** | **`+9.0%` relative increase** |
| **Mean Top-10 Policy Overlap** | — | — | **`8.34 / 10` shared movies** |
| **Ranking Objective** | Predicted preference | Predicted incremental response | Observational vs. causal |

*Simulator training rates (Cell 10, `40,000` pairs):* `W = 1`: `50.0%` (`Y = 1` rate `0.4063`) · `W = 0`: `50.0%` (`Y = 1` rate `0.3201`) · overall positive rate: `0.3632`.
*T-Learner intercepts (Cell 11):* control `−0.7970`, treatment `−0.4136`.

### Part 2 — Demo User 1861 Divergence (Top-5 from Top-25 Pool, Cell 12)

| Movie | SVD Score | Est. Uplift (`τ̂`) | Selected by SVD | Selected by Uplift |
| :--- | :---: | :---: | :---: | :---: |
| American Graffiti (1973) | `3.175` | **`0.2932`** | Yes | Yes |
| One Flew Over the Cuckoo's Nest (1975) | `3.444` | **`0.2704`** | Yes | Yes |
| Bridge on the River Kwai, The (1957) | `2.778` | **`0.2682`** | No | **Yes** (promoted) |
| 2001: A Space Odyssey (1968) | `3.287` | **`0.2630`** | Yes | Yes |
| Dances with Wolves (1990) | `3.068` | **`0.2433`** | No | **Yes** (promoted) |
| Back to the Future (1985) | **`3.474`** | `0.1863` | Yes | **No** (dropped) |
| Saving Private Ryan (1998) | `3.229` | `0.1803` | Yes | **No** (dropped) |

---

## Tech Stack

| Layer | Technology | Version (Verified) | Purpose |
| :--- | :--- | :---: | :--- |
| Language & Runtime | Python | `3.11.4` | Core implementation |
| Notebook Environment | Jupyter Notebook (`.ipynb`) | — | Interactive execution & outputs |
| Data Processing | `pandas` | `3.0.6` | `.dat` parsing, pivots, joins, scorecards |
| Numerical Computing | `NumPy` | `2.4.6` | Matrix ops, RNG, RMSE, uplift simulation |
| Machine Learning | `scikit-learn` | `1.9.0` | `TruncatedSVD`, `MultiLabelBinarizer`, `cosine_similarity`, `train_test_split`, `StandardScaler`, `LogisticRegression`, `make_pipeline` |
| Visualization | `Matplotlib` | `3.11.2` | Dual-axis comparison & 2×2 diagnostic charts |
| Dataset | MovieLens 1M (`.dat`) | 1M ratings | Anonymous ratings & movie genre metadata |

---

## Project Structure

```text
.
├── Code.ipynb                         # Main dual-paradigm notebook (36 cells: 16 code, 20 markdown)
├── Guide.md                           # Theory, cell-by-cell mapping & viva voce Q&A guide
├── README.md                          # Project overview, diagrams & verified results
├── docs/
│   └── assets/
│       └── architecture.svg           # Hand-designed hero architecture graphic (light/dark safe)
└── Neflix-Recommendation/             # MovieLens 1M dataset (note folder spelling: "Neflix")
    ├── README                         # Original GroupLens dataset description, usage license & citation
    ├── movies.dat                     # 3,883 movies (MovieID::Title::Genres, latin-1)
    ├── ratings.dat                    # 1,000,209 ratings (UserID::MovieID::Rating::Timestamp)
    └── users.dat                      # 6,040 user demographic rows (committed, not loaded in Code.ipynb)
```

> **Note:** Keep the folder name `Neflix-Recommendation/` as-is unless you also update the hardcoded paths in `Code.ipynb` Cell 2.

---

## Setup & Running

### Prerequisites

- Python `3.11+`
- No API keys or `.env` files are required. All data files are already inside `Neflix-Recommendation/` and no external network calls are made during execution.

### Install Dependencies

There is no `requirements.txt` in this repository. Install the required libraries manually:

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

### Run the Notebook

Launch Jupyter from the repository root so relative paths to `Neflix-Recommendation/*.dat` resolve properly:

```bash
jupyter notebook Code.ipynb
```

Then choose **Kernel → Restart & Run All** to execute all 16 code cells in order (takes roughly 40–60 seconds locally).

### Environment Variables

None required.

### Testing / Verification

There is no automated test suite (`pytest` / CI). Built-in validation checks execute inside `Code.ipynb`:

- **Cell 6:** Calls `recommend_movies(user_id=99999)` and `recommend_movies(user_id=42, n=0)` to verify graceful error messages.
- **Cell 7:** Calls `get_similar_movies('The Matrix (1999)', top_n=5)`, `get_similar_movies('the matrix', top_n=5)`, `get_similar_movies('Nonexistent Movie 999')`, and `get_similar_movies('Toy Story', top_n=-1)`.
- **Cell 9:** Asserts disjoint train/eval user sets (`len(set(train_causal_users) & set(test_causal_users)) == 0`).

*Verification status during documentation:* Executing all code cells extracted from `Code.ipynb` in Python `3.11.4` succeeded with exit code `0` in ~41 seconds and reproduced the saved notebook outputs. `pip install` and interactive `jupyter notebook` UI launch were **not** re-run in this environment.

---

## Usage Examples

### Personalized SVD Recommendations (Part 1, Cell 5–6)

```python
recommend_movies(user_id=42, n=10)
```

Returns a ranked DataFrame (`Rank`, `MovieID`, `Title`, `Genres`, `Predicted Score`) excluding movies already rated in `train_ratings`. Top 3 results for User 42 in the saved notebook:

| Rank | MovieID | Title | Genres | Predicted Score |
| :---: | :---: | :--- | :--- | :---: |
| 1 | `1374` | Star Trek: The Wrath of Khan (1982) | Action\|Adventure\|Sci-Fi | `5.137` |
| 2 | `2571` | Matrix, The (1999) | Action\|Sci-Fi\|Thriller | `4.623` |
| 3 | `2407` | Cocoon (1985) | Comedy\|Sci-Fi | `3.203` |

### Content-Based Movie Similarity (Part 1, Cell 7)

```python
get_similar_movies('the matrix', top_n=5)
```

Handles case-insensitivity, leading articles (`The Matrix` → `Matrix, The`), and token matching, returning the top 5 other titles ranked by multi-hot genre cosine similarity (`Johnny Mnemonic (1995)`, `Nemesis 2: Nebula (1995)`, `Terminator 2: Judgment Day (1991)`, `Solo (1996)`, `Arrival, The (1996)` — all `1.0`).

### Causal Uplift Scoring (Part 2, Cell 11)

```python
model_control = make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=500))
model_treatment = make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=500))

model_control.fit(ctrl_data[feature_cols], ctrl_data['Y'])
model_treatment.fit(treat_data[feature_cols], treat_data['Y'])

eval_feat_df['mu0'] = model_control.predict_proba(eval_feat_df[feature_cols])[:, 1]
eval_feat_df['mu1'] = model_treatment.predict_proba(eval_feat_df[feature_cols])[:, 1]
eval_feat_df['uplift'] = eval_feat_df['mu1'] - eval_feat_df['mu0']
```

---

## Roadmap

- [ ] Add a pinned `requirements.txt` (or `pyproject.toml`) for one-command setup
- [ ] Extend Part 2 causal evaluation from the first `2,000` users to all `6,040` users
- [ ] Incorporate `users.dat` demographic attributes (age, gender, occupation) as pre-treatment features
- [ ] Reconcile stale prose metrics in `Guide.md` and `Code.ipynb` Cell 35 with executed outputs
- [ ] Compare T-Learner against S-Learner, X-Learner, or tree-based uplift estimators
- [ ] Add automated `pytest` tests and extract core functions from `Code.ipynb` into reusable Python modules
- [ ] Wrap recommendation and uplift re-ranking behind a serving API / interactive UI (planned, dashed in architecture diagram)

---

## Limitations & Notes

1. **Simulated causal outcomes:** MovieLens 1M is an observational ratings dataset without logged recommendation exposure. Treatment assignment (`W`) and binary outcomes (`Y`) are generated by a parametric logistic simulator (`Cell 10`), so Part 2 validates the *uplift pipeline* under controlled assumptions rather than real production lift.
2. **Zero-imputation shifts RMSE:** Filling unobserved ratings with `0` before `TruncatedSVD` lowers reconstructed score magnitudes and yields `RMSE = 2.7006`; ranking metrics (`Precision@K`, `Recall@K`) are more informative here.
3. **Partial user subset in Part 2:** Cell 9 uses `np.array(user_item_matrix.index)[:2000]` (`1,600` train / `400` eval) rather than all `6,040` users.
4. **No position bias or user fatigue modeling:** Carousel rank effects and repeated-exposure fatigue are not simulated.
5. **Minor prose drift in `Guide.md` and `Code.ipynb` Cell 35:** Some narrative passages reflect an earlier run and differ slightly from the actual executed outputs in `Code.ipynb` (for example: `Guide.md` cites `5.86/10` policy overlap, `2.7013` RMSE, `~16.1%` SVD variance, and matrix width `3,683`, while `Code.ipynb` outputs `8.34/10` overlap, `2.7006` RMSE, `27.03%` variance, and width `3,679`). This README reports the **actual executed notebook outputs**.
6. **Dataset directory spelling:** The folder is named `Neflix-Recommendation/` (missing the first `t`). `Code.ipynb` expects that exact name.

---

## Contributing

Contributions are welcome via issues or pull requests. For code changes:

1. Keep `RANDOM_SEED = 42` intact so results remain reproducible.
2. Re-run `Code.ipynb` top-to-bottom and confirm all cells execute without errors before committing.
3. Update `README.md` metrics if model parameters, splits, or evaluation cohorts change.
4. Avoid committing large temporary archives or personal data.

---

## License & Dataset Citation

- **Repository code:** No software `LICENSE` file is currently present in this repository. Please contact the repository owner before redistributing or reusing the code outside academic study.
- **MovieLens 1M dataset (`Neflix-Recommendation/`):** Governed by the GroupLens Research license documented in [`Neflix-Recommendation/README`](Neflix-Recommendation/README) — permitted for **research use only**, with attribution required, no endorsement implied, and **no redistribution or commercial use** without prior permission from the GroupLens Research Project at the University of Minnesota.

> F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages. DOI: https://doi.org/10.1145/2827872
