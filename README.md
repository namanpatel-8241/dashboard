# Do FDA Label Nutrients Predict Health?

Interactive dashboard for the NHANES 2017–2018 project: do the 13 nutrients on the FDA label predict health
outcomes (HbA1c, waist-to-height ratio) as well as other combinations of diet features?

| Tab | Source notebook | Reads |
|---|---|---|
| Overview | `combining.ipynb`, `DATA_DICTIONARY.md` | `data/data_dictionary.csv`, `data/results/` |
| Exploratory analysis | `eda_andrew.ipynb` | `data/analytic_cohort.csv` (computed live) |
| Predictive model | `modeling.ipynb` | `data/results/*.csv` |
| Clustering | exploratory (no clustering model in the notebooks yet) | `data/analytic_cohort.csv` (computed live) |

## Project layout

```
index.html            GitHub Pages launcher (stlite): lists every file to load
app.py                entry point, builds the four tabs
config.py             titles, colors, outcomes, cohort funnel numbers
features.py           LABEL / HEURISTIC / POOL feature lists and discursive costs (copied from the notebooks)
data_loader.py        loads the cohort, dictionary and results CSVs (None if missing)
theme.py              CSS + Plotly theme
tabs/                 one file per tab
data/analytic_cohort.csv      YOU ADD: the final cohort from combining.ipynb (public NHANES data)
data/data_dictionary.csv      column descriptions
data/results/*.csv            modeling outputs (run export_results_cell.py to refresh)
export_results_cell.py        paste at the end of modeling.ipynb
```

## Refreshing results

1. Paste `export_results_cell.py` as the last cell of `modeling.ipynb` and run it.
2. Copy the generated `data/results/` files into the repo (full size curves come from this step).
3. Save the cohort DataFrame from `combining.ipynb` as `data/analytic_cohort.csv`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## When you add a file

stlite only loads files listed in `index.html`. Add new `.py` files to `APP_FILES` and new data files to `OPTIONAL_FILES`.

## Deploy on GitHub Pages (github.io)

GitHub Pages only hosts static files, so it can't run a normal Streamlit server. This project uses [stlite](https://github.com/whitphx/stlite), which runs Streamlit and scikit-learn inside the visitor's browser. `index.html` loads your Python files and starts the app; there is no build step.

1. Push this folder to a GitHub repository, with the files at the **repo root** (`index.html` next to `app.py`).
2. In the repo, go to **Settings → Pages**. Under **Build and deployment**, set **Source** to **Deploy from a branch**, choose `main` and `/ (root)`, and save.
3. After a minute or two the dashboard is live at `https://<your-username>.github.io/<repo-name>/`.

Every push to `main` updates the site.

**Test locally** (the page must be served over HTTP, not opened as a file):

```bash
python -m http.server 8000
# then open http://localhost:8000
```

**When you add files:** list any new Python file in the `APP_FILES` array near the top of `index.html`, or the app won't find it. If you add a package, add it to `REQUIREMENTS` there as well.

**Things to know**

- **Everything in the repo is public**, including `data/nutrition_data.csv`. Don't publish data that is private or restricted.
- The first load takes 20 to 60 seconds while the browser downloads Python and scikit-learn. After that it is cached.
- All computation runs in the visitor's browser, single-threaded. Logistic regression is fast; random forest and gradient boosting are slower, especially with many CV folds or very large datasets.
- Only packages available for Pyodide (pure-Python wheels or Pyodide builds) will install.
- `index.html` pins the stlite version (`@stlite/browser@1.8.1`). Keep the CSS and JS URLs on the same version.

## Alternative: Streamlit Community Cloud

If you'd rather run a full Python server (faster for big data or heavy models):

1. Push this folder to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, and pick the repo, branch, and `app.py`.
3. Deploy. The app lives at a `streamlit.app` URL instead of `github.io`.
