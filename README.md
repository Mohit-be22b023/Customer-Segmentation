# Customer-Segmentation

# E-Commerce Customer Segmentation Using K-Means Clustering

Segmenting 39,848 e-commerce customers into four behavioural groups using K-Means, so that marketing effort can be aimed at a specific behaviour instead of the whole customer base.

**Stack:** Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Jupyter

---

## Problem

An e-commerce business has 250,000 transactions and no view of *how* its customers differ. Total revenue per customer answers "who spends most", but not "why" — a customer who places eight moderate orders and one who places four very large ones can have similar lifetime value while needing completely different campaigns.

This project builds customer-level behavioural features from raw transaction data, clusters them with K-Means, and translates the resulting groups into targeted actions.

**Deliberately out of scope:** RFM analysis and RFM scoring, and any supervised model (Random Forest, XGBoost, logistic regression, neural networks). K-Means is unsupervised, so no accuracy, F1 or ROC metric is reported anywhere.

---

## Dataset

| File | Rows | Role |
|---|---|---|
| `sales.csv` | 250,000 | Transactions — the only source of behaviour |
| `products.csv` | 2,000 | Product category lookup |
| `customers.csv` | 40,000 | Coverage check only (registered vs transacting) |

Period covered: **2024-06-01 to 2026-06-30**. No name, email, phone, city, age or tier field is used as a clustering feature.

One structural finding shaped the whole pipeline: **every `Order_ID` appears exactly once**, so an order contains a single product line. That makes "number of distinct products" and "number of orders" nearly the same variable — see Feature Selection below.

---

## Pipeline

```
Raw transactions (250,000)
  └─ Cleaning ─────────────► 224,996 realised orders
        • parse dates
        • drop Cancelled / Returned (25,000 — never became revenue)
        • drop non-positive amounts (4)
        • no high-value customers removed
  └─ Aggregate ────────────► 39,848 customer profiles (one row each)
  └─ Feature selection ────► 6 candidates → 3 non-redundant features
  └─ log1p + StandardScaler
  └─ K = 2…10 (elbow + silhouette + robustness checks)
  └─ KMeans(n_clusters=4, random_state=42, n_init=10)
  └─ Profiling → business interpretation → recommendations
```

### Features engineered

| Feature | Definition | Used for clustering |
|---|---|---|
| `Total_Spending` | Sum of order amounts | ✅ (log1p) |
| `Purchase_Frequency` | Count of unique orders | ✅ |
| `Average_Order_Value` | Spending ÷ orders | ✅ (log1p) |
| `Product_Diversity` | Unique products bought | ❌ profiling only |
| `Total_Quantity` | Total units bought | ❌ profiling only |
| `Category_Diversity` | Unique categories bought | ❌ profiling only |

### Why three features, not six

| Dropped | Correlation with `Purchase_Frequency` | Reason |
|---|---|---|
| `Product_Diversity` | **0.998** | Same variable under another name (98.2% of customers have identical values) |
| `Total_Quantity` | 0.917 | Adds almost no independent signal |
| `Category_Diversity` | 0.567 | Only three possible values, std 0.61 — too coarse to separate customers |

K-Means uses Euclidean distance, so two features carrying the same information silently double the weight of that behaviour.

---

## Choosing K — the interesting part

Silhouette **peaks at K=2 (0.423)**, not at the chosen K. The notebook states this plainly rather than quietly picking the number that tells a nicer story:

| K | Inertia | Inertia drop | Silhouette |
|---|---|---|---|
| 2 | 66,309 | — | **0.4229** |
| 3 | 46,517 | 19,792 | 0.3595 |
| **4** | **35,439** | **11,078** | **0.3513** |
| 5 | 29,177 | 6,261 | 0.3529 |
| 6 | 25,160 | 4,017 | 0.3354 |

**Why not K=2** — a two-way split only reproduces a high-value / low-value divide that a revenue sort already gives. It carries no information about *how* customers reach their value, so it cannot support differentiated marketing. A high silhouette on a trivial split is a statistical result, not a useful one.

**Why not K=5** — a crosstab of the K=4 vs K=5 assignments shows the fifth centroid does not find a new behaviour; it halves an existing cluster (59% / 39%). Both halves keep a below-average basket (12,894 and 9,695 vs a base average of 23,705), so both would receive the same strategy. An extra group to manage, no extra action to take.

**Why K=4** — silhouette across K=3–5 is tied within 0.008, far too narrow to declare a winner, so the inertia bend and business readability break the tie.

### Was the log transform actually worth it?

Tested rather than assumed, because `log1p` slightly *over*-corrected the skew (1.40 → −1.18 and 2.08 → −0.94):

| Feature set | Silhouette @ K=4 | Stability (mean ARI, 5 resample pairs) |
|---|---|---|
| Raw | **0.3692** | 0.9511 |
| Log-transformed | 0.3513 | **0.9882** |

Raw features score *higher* on silhouette. They are also less stable: refitting on different 80% subsamples moves the boundaries, because a handful of very-high-spending customers pull the centroids around. A segmentation whose membership shifts on resampling cannot be handed to a marketing team, so the small silhouette advantage was given up deliberately.

---

## Results

Final model: `KMeans(n_clusters=4, random_state=42, n_init=10)` · inertia 35,439 · silhouette 0.351

| Cluster | Segment | Customers | Avg spending | Freq | AOV | Revenue share |
|---|---|---|---|---|---|---|
| 1 | High-Value Loyalists | 10,850 (27.2%) | 228,510 | 8.5 | 27,315 | **46.5%** |
| 3 | Big-Ticket Occasional Buyers | 13,659 (34.3%) | 165,618 | 4.5 | **38,068** | **42.5%** |
| 0 | Frequent Value Seekers | 11,475 (28.8%) | 48,272 | 5.0 | 10,272 | 10.4% |
| 2 | Low-Engagement Customers | 3,864 (9.7%) | 8,467 | 3.5 | 2,692 | 0.6% |

Segment names are assigned **programmatically after profiling** — from spend rank plus whether frequency or basket size is the relatively stronger behaviour — not hardcoded before seeing the numbers. Cluster integers are labels, not rankings.

### Key findings

- **62% of customers generate 89% of revenue**, but through two different behaviours — one group buys often, the other buys big. A single "top customer" campaign would be the wrong response to both.
- `Average_Order_Value` correlates **−0.003** with `Purchase_Frequency`. Frequency and basket size are independent in this base, which is exactly what makes a four-way split possible instead of a single value ranking.
- Cluster 3 has the **highest average basket in the entire base** (38,068, above even the Loyalists) while ordering least often among the high-value groups. Its gap is frequency, not spend — the largest untapped lever available.
- Cluster 2 holds 9.7% of customers and 0.6% of revenue. All 3,864 of them together produce about as much as **143 High-Value Loyalists**.

### Recommendations by segment

| Segment | Goal | Actions | Metric to move |
|---|---|---|---|
| High-Value Loyalists | Protect | Status-based loyalty (not discounts), churn watch on order gaps, cross-category recommendations | Retention rate, order gap |
| Big-Ticket Occasional | Raise frequency | Post-purchase accessory journeys, lifecycle-timed replenishment, EMI / protection plans | Orders per year (4.5 → 8.5) |
| Frequent Value Seekers | Raise basket | Bundles and multi-buy, free-shipping threshold ≈ 13,000, trade-up recommendations | AOV (from 10,272) |
| Low-Engagement | Re-engage cheaply | One automated win-back cycle, automated channels only, cap the spend and stop | Reactivation rate vs cost |

---

## Repository contents

| File | Description |
|---|---|
| `Ecommerce_Customer_Segmentation_KMeans.ipynb` | Full analysis, 17 sections, all outputs and 13 figures pre-rendered |
| `customer_features.csv` | 39,848 customers × 6 engineered features |
| `customer_clusters.csv` | Same customers with `Cluster` and `Segment` labels |
| `cluster_profile.csv` | Cluster-level summary table |
| `README.md` | This file |

## Running it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Ecommerce_Customer_Segmentation_KMeans.ipynb
```

Place `sales.csv`, `products.csv` and `customers.csv` in the same folder as the notebook — the data path falls back to the working directory automatically, so no edits are needed. Every random operation is seeded with `random_state=42`, so a re-run reproduces the numbers above exactly. Full execution takes a few minutes, mostly the silhouette and stability loops.

---

## Limitations

- K-Means assumes roughly spherical, similarly-sized clusters. A silhouette of 0.351 indicates real but moderate separation — customers near a boundary could reasonably belong to either side.
- Silhouette was computed on a fixed 10,000-customer sample; exact computation is O(n²).
- `Total_Spending ≡ Purchase_Frequency × Average_Order_Value`, so the three features are not fully independent. It was kept because it is the measure the business actually manages; the notebook flags the overlap openly.
- Segments describe **behaviour to date**. They are not predictions, and no causal claim is made about campaign outcomes.
- **No business-impact figure is claimed.** Any revenue or conversion improvement would require an A/B test against a holdout group, which is outside the scope of an unsupervised segmentation.
- 86 registered customers have never transacted. They have no behaviour to cluster on and are excluded rather than imputed.
