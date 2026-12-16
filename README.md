# Unintentional poisoning mortality across WHO regions

**Vijay Rangaswamy · 185 countries · 2023**

Can two countries have similar mortality rates but belong to different WHO regions? In this snapshot, the two sex-specific rates separate countries into two broad groups, yet they give little information about geography. A random forest identified the correct WHO region for **14 of 47** held-out countries. Always choosing the most common training region got **13** right.

![Male and female mortality rates by country, coloured by Ward cluster](profiles.png)

## Explore the data

Download [dashboard.html](dashboard.html) and open it locally. Choose a region, select a point or find a country in the menu. Countries with identical rates share a point. The model panel always evaluates all six regions. No network connection is necessary.

## Two patterns in the reported rates

| Ward group | Countries | Mean female rate | Mean male rate |
|---|---:|---:|---:|
| 1 | 162 | 0.37 | 0.87 |
| 2 | 23 | 1.73 | 3.44 |

Rates are deaths per 100,000 people in the respective sex group. Each country receives equal weight. These means describe countries, not population-weighted global mortality. Ward clustering used Euclidean distances on standardized rates. Two groups had the highest [silhouette score](silhouette.csv) of the five choices tested, at 0.658. The groups are descriptive and do not establish causes or clinical risk categories.

## How much do the rates reveal about geography?

| Evaluation | Forest accuracy | Majority accuracy | Forest macro F1 |
|---|---:|---:|---:|
| Stratified holdout | 29.8% | 27.7% | 0.224 |
| Stratified five-fold mean | 31.9% | 27.0% | 0.228 |
| Grouped five-fold mean | 37.1% | 19.5% | 0.235 |

The forest uses the two rates only, without country identifiers or clusters. It uses 300 trees, depth 5, a minimum leaf size of 3 and balanced bootstrap weights. Each fold fits a separate majority baseline. Seed 42 fixes the splits and forest.

There are only 111 distinct rate pairs. The grouped check keeps exact matches together. Its test folds vary from 24 to 48 countries and differ in regional composition. The table gives each fold equal weight. The higher grouped accuracy does not establish a better model. Macro F1 remains low. See [per-fold results](evaluation.csv).

## Reproduce

Use Python 3.11 in a fresh virtual environment. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

The script rebuilds the chart, dashboard and CSV results. [analysis.ipynb](analysis.ipynb) provides a shorter walkthrough using the same functions. Use Jupyter with the same environment to run it.

## Source and limits

World Health Organization, [Mortality rate attributed to unintentional poisoning](https://data.who.int/indicators/i/55CF708/84FD3DE), SDG 3.9.3, [SDGPOISON API](https://ghoapi.azureedge.net/api/SDGPOISON), accessed 11 November 2026. Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with [WHO additional terms](https://data.who.int/about/data/terms-and-conditions). Credit to the countries providing the underlying data. Independent analysis without WHO endorsement.

The derived [extract](countries.csv) retains 2023 COUNTRY observations, pivots SEX_FMLE and SEX_MLE NumericValue into columns and joins the country name and ParentLocationCode. Both rates were available for all 185 countries. The original estimates were not modified. The analysis adds group labels, comparisons and charts. It uses point estimates from one year and does not model uncertainty, reporting differences or individual outcomes.
