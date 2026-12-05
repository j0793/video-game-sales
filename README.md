# Video Game Sales: Data Mining Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/j0793/video-game-sales/blob/main/notebooks/video_game_sales_pipeline.ipynb)

- **Presentation:** https://j0793.github.io/video-game-sales/ (arrow keys, Space or the dots on the right to move between sections)
- **Business memo (PDF):** https://j0793.github.io/video-game-sales/memo.pdf

CAP4767 Data Mining final project. Team: Fabiola Laplante, Kaitlin Isern, Julian Jimenez, Mackenzie Fletcher.

The project runs a data mining pipeline on the [Kaggle video game sales dataset](https://www.kaggle.com/code/gulsahdemiryurek/video-game-sales-exploratory-data-analysis/input?select=vgsales.csv) (VGChartz, about 16.6k releases, sales in millions of units). We take the role of the analytics team at a video game consulting firm advising clients on where to invest. The data ends in 2016, so the goal is a well-supported historical read of the market, not a current recommendation.

## Question

**Which genre × region combinations have historically delivered the strongest and most consistent sales, and which publishers are best positioned to capitalize on them?**

| Section | Question | Technique |
|---|---|---|
| Layer 0 | Clean and engineer the data | pandas |
| Layer 1 | How do genres differ by region, and which combinations offer the best risk/return? | EDA |
| Layer 2 | Which genre × region premiums survive controls for platform, timing and franchise? | Logistic + OLS (two-part regression) |
| Layer 3 | How do sales move with the console cycle, and what's the outlook? | Time series forecasting |
| Layer 4 | Which publishers are dominant, and who leads the top cells? | RFM (Recency, Frequency, Magnitude) + K-means |
| Final Insights | Where, with whom, when, and how much? | Synthesis + dollar sizing |

## Deliverables

| # | Deliverable | Where |
|---|---|---|
| 1 | Colab notebook: full pipeline, every cell explained, including what we tried that didn't work | `notebooks/video_game_sales_pipeline.ipynb` |
| 2 | Business memo (2 pages, C-suite audience, decisions and dollars) | `docs/memo.pdf` |
| 3 | Presentation (5–8 minutes) | `docs/index.html` on GitHub Pages |

## Repo structure

```
data/
  vgsales.csv                       # raw data, never edited
docs/                               # GitHub Pages site
  index.html                        # six-section presentation, arrow-key navigation
  data.js                           # the numbers the presentation shows (written by notebook cell F.6)
  memo.pdf                          # business memo
notebooks/
  video_game_sales_pipeline.ipynb   # the full pipeline
```

The notebook runs in Colab as-is: the badge above opens the latest pushed version. Without a local copy of the data it reads the raw CSV from this repo on GitHub, so **the repo must stay public**.

## Data decisions

- **Modeling window: 1995–2014.** Games from 2015–16 were still selling when the data was scraped (median sales per release fall to 0.09M and 0.05M, against about 0.15M normally).
- **The 2012 coverage break is kept, with a flag.** Release counts halve after 2011, but median sales per release hold steady (0.17M → 0.18M), so fewer games were tracked rather than the market shrinking. 2012–14 contains the 8th-generation launch, so it stays in, with a `post_2012` flag and per-release metrics.
- **Cleaning:** missing or out-of-range years (275 rows), VGChartz split records such as `(JP sales)` (resolved to one row per release) and an exact duplicate are removed; remakes that share a name get their year added. 98.6% of global sales is retained.
- **Unknown publishers** stay in the genre/region work and are left out of the publisher work.
- **Skew:** the median release sells 0.17M and only 12.5% reach 1M or more, so the models work on a log scale (Layer 2 models `log(sales)` for releases that sold).
- **Platforms:** the 31 platforms are grouped into 8 families and console generations; `lifecycle_yr` (years since the platform launched) drives the console-cycle analysis.
- **Franchises** are derived from game names with a heuristic plus manual fixes (3 or more titles per franchise) and are used as a control variable.
- **Forecasts use share, not totals.** Layer 3 forecasts each genre's share of its region's yearly sales, which the 2012 coverage break affects far less than totals.
- **Units, not dollars.** Final Insights and the memo convert units to dollars with cited average US retail prices ($34 / $39 / $41 per game).

## Scope

We first planned eight analyses. Title-level clustering, publisher churn modeling and a neural network gap model were cut to keep the analysis focused on what the memo and presentation need.

## Updating the presentation

The page reads every number from `docs/data.js`. After a change to the notebook, run it inside a local clone of the repo (Jupyter or VS Code): cell F.6 rewrites `docs/data.js`; then commit it. In Colab, F.6 only displays the numbers.

## Things to watch out for

- The `releases_long` table names regions in full (`North America`, etc.) because `pd.read_csv` reads the string `"NA"` as missing.
- Many release × region rows have 0 sales (65% in Japan, and PC is essentially untracked there), which is why Layer 2 is a two-part model.
