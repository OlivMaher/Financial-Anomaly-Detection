# Financial Anomaly Detection in Simulated Payment Networks

A machine learning project that benchmarks classical models and a Graph Convolutional Network (GCN) for detecting fraudulent activity in a synthetic transaction graph.

## Overview

This project builds a full pipeline from scratch: a configurable payment network simulator, a feature engineering layer, and a model comparison suite. The central question is whether statistical and graph-structural features are sufficient to detect different categories of financial anomalies or whether a graph-native model like a GCN offers a meaningful advantage.

**Short answer:** feature quality dominates. Amount and burst anomalies are reliably detectable; chain and circular anomalies remain hard regardless of model choice.

## Results

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.301 | 0.583 | 0.397 | 0.718 |
| Random Forest | 0.636 | 0.219 | 0.326 | 0.697 |
| Gradient Boosting | 0.667 | 0.292 | 0.406 | 0.681 |
| SVM | 0.400 | 0.458 | 0.427 | 0.698 |
| Isolation Forest | 0.287 | 0.323 | 0.304 | 0.611 |
| One-Class SVM | 0.352 | 0.396 | 0.373 | 0.624 |
| GCN | 0.576 | 0.396 | **0.469** | 0.683 |

### Per-Anomaly Detection Rates (best supervised model — SVM)

| Anomaly Type | Detected |
|---|---|
| Amount | 86% (19/22) |
| Burst | 68% (19/28) |
| Chain | 17% (4/24) |
| Circular | 9% (2/22) |

## How It Works

### 1. Network Simulation

A synthetic payment network is generated over 14 days with 3,000 users. Key properties:

- Transaction rates follow a **Poisson distribution** around a log-normal base rate
- Transaction amounts follow a **log-normal distribution** (heavy-tailed, as in real financial data)
- Recipients are selected via **preferential attachment**, producing hub nodes resembling merchants or banks

Four anomaly types are injected into a random 4% of users each:

| Type | Description |
|---|---|
| **Burst** | Sudden spike in transaction frequency |
| **Amount** | Transaction values drawn from a shifted distribution |
| **Circular** | Closed loop of transactions returning funds to the origin |
| **Chain** | Sequential coordinated transactions across multiple users |

### 2. Feature Engineering

Transactions are aggregated into a **user-level feature matrix**. Features are grouped by the anomaly type they target:

- **Amount features** — mean, std, skew, max, 95th/99th percentiles (targets amount anomalies)
- **Temporal features** — inter-arrival time statistics: mean, std, min, max (targets burst anomalies)
- **Counterparty features** — unique sender/receiver counts, interaction diversity
- **Graph structural features** — in/out-degree, degree imbalance, chain score, closeness centrality, hub score (targets chain and circular anomalies without explicit cycle enumeration)

### 3. Models

**Supervised** (trained with anomaly labels):
- Logistic Regression
- Random Forest
- Gradient Boosting Trees
- Support Vector Machine (SVM)

**Unsupervised** (trained on normal users only):
- Isolation Forest
- One-Class SVM

**Graph-based:**
- 2-layer Graph Convolutional Network (GCN) for node-level classification

### 4. Evaluation

Each model is evaluated on precision, recall, F1-score, and ROC-AUC. A per-anomaly-type breakdown is reported to diagnose which fraud categories each model actually captures.

## Key Findings

- **Feature quality is the dominant factor.** Models consistently detect amount and burst anomalies but fail on chain and circular ones not because the models are inadequate, but because structural features don't encode sufficient signal at the user level.
- **The GCN does not significantly outperform classical models.** When node features are weak, graph message passing propagates uninformative representations rather than amplifying structural signal.
- **The core limitation** is a gap between the anomaly injection mechanism and the features designed to detect it. Chain and circular anomalies span 3–5 hops, but the 2-layer GCN's receptive field covers only 2-hop neighborhoods. Deeper architectures (e.g., GraphSAGE) or subgraph-level features would be needed to close this gap.

## Setup

### Requirements

```bash
pip install numpy pandas networkx matplotlib seaborn scikit-learn torch torch-geometric
```

### Configuration

Simulation parameters are set in `SIM_CONFIG` at the top of the notebook:

```python
SIM_CONFIG = {
    'n_users': 3000,
    'sim_duration': 14,       # days
    'base_tx_rate': 3.2,      # average transactions per user per day
    'amount_mu': 4.8,         # log-normal mu for transaction amounts
    'amount_sigma': 1.0,
    'pa_alpha': 0.65          # preferential attachment strength
}
```

## Project Structure

```
FinancialAnomaly.ipynb
│
├── Section 1 — Setup & config
├── Section 2 — Network simulator (PaymentSimulator class)
├── Section 3 — Anomaly verification & visualizations
├── Section 4 — Feature extraction & correlation analysis
├── Section 5 — Supervised models (LR, RF, GBT, SVM)
├── Section 6 — Unsupervised baselines (Isolation Forest, One-Class SVM)
└── Section 7 — Graph Convolutional Network (GCN)
```
