# Video Game Sales: Data Mining Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/j0793/video-game-sales/blob/main/notebooks/video_game_sales_pipeline.ipynb)

**Presentation:** https://j0793.github.io/video-game-sales/ (arrow keys or Space to advance, `T` resets the timer)
**Business memo (PDF):** https://j0793.github.io/video-game-sales/memo.pdf

CAP4767 Data Mining final project. Team: Fabiola Laplante, Kaitlin Isern, Julian Jimenez, Mackenzie Fletcher.

The project runs a data mining pipeline on the [Kaggle video game sales dataset](https://www.kaggle.com/code/gulsahdemiryurek/video-game-sales-exploratory-data-analysis/input?select=vgsales.csv) (VGChartz, about 16.6k releases, sales in millions of units). We take the role of the analytics team at a video game consulting firm advising clients on where to invest. The data ends in 2016, so the goal is a well-supported historical read of the market, not a current recommendation.

## Question

**Which genre × region combinations have historically delivered the strongest and most consistent sales, and which publishers are best positioned to capitalize on them?**

| Section | Sub-question | Technique |
|---|---|---|
| Layer 0 | Clean and engineer the data | pandas |
| Layer 1 | How does each genre's regional mix differ, and which combinations offer the best risk/return? | EDA |
| Layer 2 | What sales premium does each genre × region pair carry, controlling for platform, console lifecycle and franchise? | Two-part regression: logistic (reach) + OLS (performance) |
| Layer 3 | How do the top combinations move across the console-generation cycle, and what's the outlook for the next cycle? | Time series forecasting |
| Layer 4 | Which publishers are dominant, steady or fading, and which are strongest in the top combinations? | RFM (Recency, Frequency, Magnitude) + K-means |
| Final Insights | Where to invest, with whom, and roughly how much it's worth | Synthesis + unit-to-dollar conversion |

## Deliverables

| # | Deliverable | Source |
|---|---|---|
| 1 | Colab notebook: full pipeline, every cell explained, including what we tried that didn't work | `notebooks/video_game_sales_pipeline.ipynb` |
| 2 | Business memo (1–2 pages, C-suite audience, decisions and dollars) | `docs/memo.pdf` |
| 3 | Presentation (5–8 minutes) | `docs/` site on GitHub Pages, built from notebook cell F.6 |

## Repo structure

```
data/
  vgsales.csv                       # raw data, never edited
docs/                               # presentation site (GitHub Pages)
  index.html                        # six-section story with arrow-key navigation
  data.js                           # numbers the page shows, written by notebook cell F.6
  memo.pdf                          # two-page business memo for the C-suite
notebooks/
  video_game_sales_pipeline.ipynb   # the full pipeline
```

The notebook runs in Colab as-is: use the badge above, which always opens the latest pushed version. If there's no local copy of the data, it reads the raw CSV from this repo on GitHub, so **the repo must stay public**.

## Status

| Section | Status |
|---|---|
| Layer 0: Cleaning | Done |
| Layer 1: EDA | Done |
| Layer 2: Regression | Done |
| Layer 3: Time series | Done |
| Layer 4: RFM + K-means | Done |
| Final Insights | Done |

## Data decisions

- **Modeling window: 1995–2014.** Games from 2015–16 were still selling when the data was scraped (median sales per release fall to 0.09M and 0.05M, against about 0.15M normally).
- **The 2012 coverage break is kept, with a flag.** Release counts halve after 2011, but median sales per release hold steady (0.17M → 0.18M), so fewer games were tracked rather than the market shrinking. 2012–14 contains the 8th-generation launch, so we keep it and use a `post_2012` flag and per-release metrics.
- **Records removed:** missing or out-of-range years (275 rows), VGChartz split records such as `(JP sales)` (resolved to one row per release), and exact duplicates. Remakes that share a name get their year added. 98.6% of global sales is retained.
- **Unknown publishers** stay in the genre/region work and are left out of the publisher work.
- **Skew:** the median release sells 0.17M and only 12.5% reach 1M or more, so models use `log1p(sales)`.
- **Platforms:** the 31 platforms are grouped into 8 families and console generations. `lifecycle_yr` (years since the platform launched) drives the console-cycle analysis.
- **Franchises** are derived from game names with a heuristic plus manual fixes (3 or more titles per franchise) and are used as a control variable.
- **Forecasts use share, not totals.** Layer 3 forecasts each genre's share of its region's yearly sales, which is far less affected by the 2012 coverage break than total sales.
- **Units, not dollars.** The memo converts units to dollars using a cited average selling price, shown as a low/high range.

## Scope notes

We originally planned eight analyses. We cut title-level clustering, publisher churn modeling (churn labels were unreliable around the 2012 coverage break) and a neural network gap model. The focus is the story the memo and the presentation can carry.

## Updating the presentation

The page reads every number from `docs/data.js`. After a change to the notebook, run it inside a local clone of the repo (Jupyter or VS Code): cell F.6 rewrites `docs/data.js`, then commit it. In Colab, F.6 only displays the numbers.

## Things to watch out for

- In `releases_long.csv`, the `region` column uses full names (`North America`, etc.) because `pd.read_csv` reads the string `"NA"` as missing.
- Many release × region rows have 0 sales (65% in Japan), which is why Layer 2 is a two-part model. PC is effectively untracked in Japan.
