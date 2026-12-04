# Project Plan — Video Game Sales Data Pipeline

CAP4767 Data Mining — Final Project
Team: Fabiola Laplante, Kaitlin Isern, Julian Jimenez, Mackenzie Fletcher

> Working draft. Edit freely; this file is the team's shared map of the pipeline.

---

## Framing

We act as the analytics team at a video game marketing/consulting firm advising clients on where to invest. The data ends in 2016, so the goal is a well-supported, historical inference about how the market behaves, not a live 2026 recommendation. The project exists to demonstrate the full data mining pipeline.

## Main question

**Which genre × region combinations have historically delivered the strongest and most consistent sales, how do console lifecycles and franchises shape that performance, and which publishers are best positioned to capitalize on them?**

- **Focus:** genre × region combinations
- **RFM unit:** publishers
- **Context layer:** consoles (platform families and generations, which supply the lifecycle "seasonality")
- **Supporting feature:** franchises (derived from game names)

## Sub-questions

| # | Sub-question | Technique |
|---|---|---|
| SQ1 | How does each genre's regional sales mix differ, and how has it shifted across console generations? | EDA |
| SQ2 | Which genre × region combinations offer the best risk/return (high typical sales, low volatility)? | EDA: consistency metrics |
| SQ3 | Do games fall into natural regional archetypes, and which genres and platform families make up each one? | K-means (titles) |
| SQ4 | How do genre × region sales move across the console-generation cycle, and what does that project for the next cycle? | Time series + regression |
| SQ5 | After controlling for platform, lifecycle timing and franchise status, what sales premium does each genre × region pair carry? | Regression |
| SQ6 | Which publishers are dominant, steady, fading or one-hit? | RFM + K-means (publishers) |
| SQ7 | Which publisher traits predict a publisher going inactive? | Logistic regression (churn-adjacent) |
| SQ8 | Where does the model expect high sales but the market has few titles? | Neural network (gap scoring) |
| Synthesis | Which low-churn-risk publishers are strongest in the top-performing combinations? | SQ2/SQ5 joined with SQ6/SQ7 |

---

## Data notes and decisions

Source: Kaggle `vgsales.csv` (VGChartz scrape, ~2016). 16,598 rows, 11 columns. Sales are **millions of units**, not revenue.

| Issue | Finding | Decision |
|---|---|---|
| Missing `Year` | 271 rows | Drop |
| Out-of-range years | 2017 (3 rows), 2020 (1 row) | Drop |
| Missing / `Unknown` publisher | 58 NaN + 203 `Unknown` | Keep for genre/region work; exclude from publisher work (`publisher_known` flag) |
| Split records | 149 rows with suffixes like `(JP sales)` or `(US weekly sales)`: partial regional tallies of the same release (0.45% of sales) | Drop a variant when the base row exists; otherwise keep the largest variant and rename it to the base name |
| Exact duplicates | A few repeated Name + Platform + Year rows | Keep the highest-selling row |
| Same name, different game | e.g. *Need for Speed: Most Wanted* (2005 and 2012) | Same Name + Platform with different years gets the year appended to the later one |
| Impossible years | A release dated before its platform launched (e.g. a DS game in 1985) | `year_suspect` flag; lifecycle year set to missing |
| Immature sales | Median sales per release falls to 0.09M (2015) and 0.05M (2016) vs ~0.15M normally; those games were still selling | **Modeling window: 1995–2014** (`in_window` flag). 2015–16 stays in the data for EDA charts about data limits |
| 2012 coverage break | Release counts halve from 2011 (1,139) to 2012 (657) while median sales per release holds (0.14 → 0.17) | **Keep 2012–2014** (it holds the 8th-generation launch); handle it as a caveat (see below) |
| Skew | Mean 0.54M, median 0.17M, max 82.7M; only 12.5% of releases reach 1M+ | Model `log1p(sales)`; report medians alongside means |
| Multi-platform rows | 16,598 releases → ~11,500 unique titles | `releases` table for platform work; `titles` rollup for publisher frequency |

### Handling the 2012 coverage break

We keep 2012–2014 rather than cutting at 2011, because cutting would drop the 8th-generation launch (PS4, Xbox One, Wii U) and leave the lifecycle analysis incomplete. The break is handled like this:

1. **`post_2012` flag** on every release.
2. **Prefer per-release metrics** (median sales, regional share, hit rate). These stay stable across the break, while counts and totals don't.
3. **Time series:** include `post_2012` as a level-shift term so the model doesn't read the drop in coverage as a market collapse.
4. **Churn labels** use outcome windows that end by 2011, so reduced coverage can't look like publishers going inactive.
5. **RFM recency:** read with the caveat that small publishers active after 2012 may be under-tracked.

---

## Pipeline layers

### Layer 0: Cleaning and feature engineering
Notebook section "Layer 0" (cells 0.1–0.11) → `data/processed/`

- Apply the decisions in the table above.
- Platform mapping: `platform_family`, `generation`, `platform_launch_year`.
- `lifecycle_yr = Year − platform_launch_year`.
- Flags: `in_window`, `post_2012`, `immature`, `publisher_known`, `year_suspect`, `hit` (≥1M global).
- Regional shares (denominator = sum of the four regions; NaN when global sales are under 0.10M).
- Franchise key from `Name` (heuristic plus manual overrides; franchise = at least 3 distinct titles).
- Outputs:
  - `releases.csv`: one row per game × platform
  - `releases_long.csv`: one row per release × region
  - `titles.csv`: one row per title (all platforms combined)

**Results of the first run:** 16,598 raw rows → 16,219 releases (98.6% of global sales kept), 14,777 of them in the 1995–2014 window, 11,246 unique titles. 275 rows dropped for missing or out-of-range years. Split records: 78 variants dropped, 41 orphans kept and renamed, 25 overlapping orphans dropped. 4 releases flagged `year_suspect`. 828 franchise keys cover 50% of releases.

**Gotchas for everyone:**
- The `region` column in `releases_long.csv` uses full names (`North America`, `Europe`, `Japan`, `Other`). We don't use `NA` because `pd.read_csv` reads the string "NA" as missing.
- Regional sales contain many zeros (the median JP sales for Action games is 0.00). Keep this in mind for the regression (see Layer 4).
- Franchise detection is a heuristic. It groups by IP, so *LEGO Star Wars* counts under `star wars`. The manual fixes are in `UMBRELLA` and `GENERIC` in cell 0.6.
- Release years are assigned per platform, so a late port can carry the original name (e.g. *Need for Speed: Most Wanted* on Wii U in 2013 isn't tagged as the 2012 remake). This affects very few rows.

### Layer 1: EDA (SQ1, SQ2)
1. Genre × region share heatmap, overall and split by generation.
2. Consistency metrics per genre × region cell (window years): median sales per release, coefficient of variation (CV) of yearly totals, hit rate, share of sales from the top 10% of releases.
3. Risk/return scatter (CV vs. median); the upper-left corner is "strong and consistent."
4. Platform family × region heatmap.
5. Data-limit charts: release counts by year (the 2012 break) and median sales by year (2015–16 immaturity).

### Layer 2: K-means on regional archetypes (SQ3)
1. Inputs: the four regional shares, with a centered log-ratio (CLR) transform (add 0.005, take logs, subtract each row's mean), then standardize.
2. k = 2–8; choose k using the elbow plot and silhouette score.
3. Profile clusters by genre, platform family and median sales; chi-square test of cluster against genre.
4. Pass cluster membership to the neural network as a feature.

### Layer 3: Time series with the console cycle as seasonality (SQ4)
1. Annual series per genre (or genre × region), 1995–2014.
2. `log(sales) ~ trend + gen_phase + post_2012`, where `gen_phase` is early/peak/late dummies or a sine/cosine term with a ~6–7 year period (check against platform lifespans and the ACF).
3. Lifecycle curve: average sales by `lifecycle_yr` across platforms.
4. Compare OLS with cycle terms vs. Holt exponential smoothing vs. ARIMA. Train 1995–2010, test 2011–2014, report MAE/MAPE.
5. Forecast one generation ahead with intervals (illustrative only). Keep scope to the top 4–6 genres or the cells identified in SQ2.

### Layer 4: Regression for genre × region premiums (SQ5)
1. Data: `releases_long.csv`, target `log1p(sales)`.
2. `log1p(sales) ~ C(genre)*C(region) + C(platform_family) + lifecycle_yr + lifecycle_yr² + is_franchise + n_platforms + C(generation)`.
3. Coefficient plot of the genre × region interaction terms with confidence intervals.
4. Time-split validation: train ≤2009, test 2010–2014.
5. Robustness check: Ridge/Lasso or gradient boosting. This also sets the neural network's baseline.
6. Zero inflation: many release × region rows are 0. If residuals look bad, try a two-part model (logistic for "sold any in this region" plus OLS on the positive rows) or a Tweedie GLM.

### Layer 5: RFM and K-means on publishers (SQ6)
1. Eligible publishers: known publisher, 5 or more unique titles in the window.
2. Anchor year 2014. **R** = 2014 − last release year; **F** = unique titles per active year; **M (Magnitude)** = median title-level global sales (total as a secondary measure).
3. Score 1–5 with `qcut` on ranked values; reverse R so 5 means most recent.
4. Segment rules: Dominant / Steady / Big but rare / Fading / Marginal.
5. K-means on the standardized raw values (R, log F, log M); cross-tabulate against the rule segments and report the adjusted Rand index.
6. Profile features: genre/region fit (share of sales in the top SQ2 cells) and franchise concentration.

### Layer 6: Logistic regression on publisher churn (SQ7)
1. Feature window 1995–2006; outcome window 2007–2011. Churn = no releases in the outcome window.
2. Eligible publishers: 3 or more titles in the feature window and active in 2004–2006.
3. Stack rolling cutoffs (2002, 2004, 2006) and use cross-validation grouped by publisher.
4. Features: R, F, M, release-count trend, genre concentration (Herfindahl index), number of platform families, JP share, franchise share, share of releases late in the platform lifecycle.
5. Report ROC AUC, PR AUC, the confusion matrix and odds ratios. Score publishers on 2014 data for the synthesis.

### Layer 7: Neural network for market gaps (SQ8)
1. MLP with four regional outputs (`log1p`), early stopping, same time split as Layer 4.
2. Benchmark against Layer 4 and report honestly if it doesn't win.
3. Gap score = predicted sales percentile − release count percentile over the genre × platform family × generation (× region) grid.
4. Only flag combinations with 5 or more actual releases where the regression/boosting models agree on the direction.

### Synthesis
Join the publisher tables: genre/region fit × churn risk × RFM segment → a 2×2 positioning chart (fit vs. churn risk). This answers "best positioned."

---

## Build order

Layer 0 → 1 → 5 → 2 → 4 → 3 → 6 → 7 → Synthesis

Once Layer 0 is done, Layers 1 and 5 can be worked on in parallel.

## Repo structure

```
data/
  vgsales.csv          # raw, never edited
  processed/           # Layer 0 exports (releases, releases_long, titles)
notebooks/
  video_game_sales_pipeline.ipynb   # the full pipeline, one section per layer
PROJECT_PLAN.md
```

## Owners

| Layer | Owner | Status |
|---|---|---|
| 0 Cleaning | Julian | In progress |
| 1 EDA | | |
| 2 K-means (titles) | | |
| 3 Time series | | |
| 4 Regression | | |
| 5 RFM / K-means (publishers) | | |
| 6 Logistic churn | | |
| 7 Neural network | | |
| Synthesis | | |
