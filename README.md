# RetailBehaviorAnalysis
Retailers need to understand who their customers are and what drives repeat purchasing . This project builds a segmentation pipeline on transaction-level retail data, then investigates whether adding richer, OLAP-derived features improves predictive modeling over a simple RFM baseline and what an OLAP cube enables beyond prediction.
# Retail Customer Behavior Analysis (OLAP + ML)

Customer segmentation and predictive modeling on the UCI Online Retail dataset — combining RFM analysis with OLAP-style multidimensional data cubes to study purchasing behavior and test whether cube-enriched features improve prediction over flat RFM alone.

## Problem

Retailers need to understand *who* their customers are and *what* drives repeat purchasing — not just track raw sales numbers. This project builds a segmentation pipeline on transaction-level retail data, then investigates whether adding richer, OLAP-derived features actually improves predictive modeling over a simple RFM baseline — and what an OLAP cube enables *beyond* prediction.

## Approach

1. **RFM Segmentation** — customers scored on Recency, Frequency, and Monetary value and bucketed into 6 behavioral segments (Best Customers, Loyal Customers, Big Spenders, Regular, Lost Cheap Customers, Lost Customers).
2. **Phase A — Flat-RFM baseline models**: SVC, MLP, and Random Forest trained to predict `Segment` using only the 3 raw RFM values.
3. **OLAP cube construction** — a multidimensional cube across **Year × Quarter × Month × Country × Category**, with the four classic OLAP operations demonstrated: slice, dice, drill-down, and roll-up.
4. **Phase B — Cube-enriched models**: 10+ additional engineered features (temporal behavior, purchase rhythm, category concentration via Herfindahl index, seasonal spend share), feeding tuned SVC/MLP/Random Forest plus Gradient Boosting and a Stacking Ensemble (RF + GB + MLP → Logistic meta-learner).
5. **Extended OLAP analysis**: pivot tables, cohort retention analysis, z-score based anomaly detection across cube cells, and market-basket product co-occurrence analysis.

## Results — and an honest finding

| Model | Phase A (flat RFM) | Phase B (cube-enriched) |
|---|---|---|
| SVC | 80.85% | 86.04% |
| MLP | 85.70% | 91.35% |
| Random Forest | **97.58%** | 96.89% |
| Gradient Boosting | — | 97.35% |
| Stacking Ensemble | — | 96.89% |

The highest accuracy in the project is actually **Phase A's plain Random Forest (97.58%)**, using only 3 raw features — slightly ahead of every Phase B model. This is expected once you consider that `Segment` was rule-derived directly from Recency/Frequency/Monetary quartile scores, so the flat-RFM prediction task is close to reconstructing a label from its own definition — a mild form of label leakage that explains the very high baseline accuracy for tree-based models.

**The real value of the OLAP-enriched cube here isn't a clean accuracy win over the baseline — it's the analysis it unlocks that a flat RFM table can't do at all**: cohort retention curves by first-purchase month, anomaly detection across country-month sales cells, and market-basket co-occurrence analysis. That distinction — knowing where enrichment helps and where it doesn't — is a more useful takeaway than a single accuracy number.

## Dataset

[UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) — transactional data from a UK-based online retailer, including invoice, product, quantity, price, customer, and country fields.

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib/Seaborn · Jupyter Notebook

## Repository Structure

```
├── DM_Base_cleaned.ipynb   # Main analysis notebook (data prep → RFM → OLAP cube → modeling → extended analysis)
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/anshahh/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook DM_Base_cleaned.ipynb
```

Run all cells top to bottom.

## Author

Anshah Hegde — [GitHub](https://github.com/anshahh) · [LinkedIn](https://linkedin.com/in/anshahhegde)
