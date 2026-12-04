# Video Game Sales — Data Mining Pipeline

CAP4767 Data Mining final project. Team: Fabiola Laplante, Kaitlin Isern, Julian Jimenez, Mackenzie Fletcher.

The project runs a full data mining pipeline on the [Kaggle video game sales dataset](https://www.kaggle.com/code/gulsahdemiryurek/video-game-sales-exploratory-data-analysis/input?select=vgsales.csv) (VGChartz, about 16.6k releases, sales in millions of units). We take the role of the analytics team at a video game consulting firm advising clients on where to invest. The data ends in 2016, so the goal is a well-supported historical read of the market, not a current recommendation.

## Question

**Which genre × region combinations have historically delivered the strongest and most consistent sales, how do console lifecycles and franchises shape that performance, and which publishers are best positioned to capitalize on them?**

| # | Sub-question | Technique |
|---|---|---|
| 1 | How does each genre's regional mix differ, and how has it shifted across console generations? | EDA |
| 2 | Which genre × region combinations offer the best risk/return? | EDA (consistency metrics) |
| 3 | Do games fall into natural regional archetypes? | K-means |
| 4 | How do sales move across the console-generation cycle, and what's projected next? | Time series + regression |
| 5 | What sales premium does each genre × region pair carry, controlling for platform, lifecycle and franchise? | Regression |
| 6 | Which publishers are dominant, steady, fading or one-hit? | RFM (Recency, Frequency, Magnitude) + K-means |
| 7 | What predicts a publisher going inactive? | Logistic regression |
| 8 | Where does the model expect high sales but the market has few titles? | Neural network (gap scoring) |
| — | Which low-risk publishers are strongest in the top combinations? | Synthesis |

## Repo structure

```
data/
  vgsales.csv                       # raw data, never edited
  processed/                        # written by Layer 0 (releases, releases_long, titles)
notebooks/
  video_game_sales_pipeline.ipynb   # full pipeline, one section per layer
```

The notebook needs to run from top to bottom. Layer 0 writes the processed tables, which later layers read.

## Pipeline

| Layer | Contents | Status |
|---|---|---|
| 0 | Cleaning and feature engineering | Done |
| 1 | EDA: genre × region shares, risk/return chart, data-limit charts | |
| 2 | K-means on regional sales shares (CLR-transformed) | |
| 3 | Time series with the console generation as the cycle; train 1995–2010, test 2011–14 | |
| 4 | Regression on `log1p(sales)` with genre × region interaction terms | |
| 5 | Publisher RFM (anchor year 2014) checked against K-means | |
| 6 | Publisher churn logistic regression (feature window ≤2006, outcome window 2007–11) | |
| 7 | MLP regional sales model and market-gap scoring | |
| — | Synthesis: publisher fit vs. churn risk | |

Build order: 0 → 1 → 5 → 2 → 4 → 3 → 6 → 7 → synthesis.

## Data decisions

- **Modeling window: 1995–2014.** Games from 2015–16 were still selling when the data was scraped (median sales per release fall to 0.09M and 0.05M, against about 0.15M normally).
- **The 2012 coverage break is kept, with a flag.** Release counts halve after 2011, but median sales per release hold steady (0.17M → 0.18M), so fewer games were tracked rather than the market shrinking. We keep 2012–14 because it contains the 8th-generation launch, and handle the break with a `post_2012` flag, per-release metrics, a level-shift term in the time-series models, and churn windows that end in 2011.
- **Records removed:** missing or out-of-range years (275 rows), VGChartz split records such as `(JP sales)` (resolved to one row per release), and exact duplicates. Remakes that share a name get their year added (*Need for Speed: Most Wanted (2012)*). 98.6% of global sales is retained.
- **Unknown publishers** stay in the genre/region work and are left out of the publisher work.
- **Skew:** the median release sells 0.17M and only 12.5% reach 1M or more, so models use `log1p(sales)`.
- **Platforms:** the 31 platforms are grouped into 8 families and console generations. `lifecycle_yr` (years since the platform launched) drives the seasonality analysis.
- **Franchises** are derived from game names with a heuristic plus manual fixes (3 or more titles per franchise). Franchises are grouped by IP, so *LEGO Star Wars* counts as `star wars`.

## Things to watch out for

- In `releases_long.csv`, the `region` column uses full names (`North America`, etc.) because `pd.read_csv` reads the string `"NA"` as missing.
- Many release × region rows have 0 sales. If the regression residuals look bad, consider a two-part model or a Tweedie GLM.
- Sales are in units, not revenue.
