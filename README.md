# Nutrients & Health Outcome Dashboard

Do the nutrients on the FDA Nutrition Facts label predict a health outcome well, or is there a better combination? This Streamlit dashboard walks through the project in four tabs:

1. **Overview**: the question, approach, and data description
2. **Exploratory analysis**: distributions, correlations, outcome differences
3. **Predictive model**: FDA label features vs. all nutrients vs. a data-driven best subset (cross-validated)
4. **Clustering**: k-means nutrient profiles and how outcome rates differ by cluster

The app runs on synthetic demo data until you add your own.

## Project layout

```
index.html          # GitHub Pages launcher (stlite): lists the files to load
.nojekyll           # tells GitHub Pages to serve files as-is
app.py              # entry point, builds the four tabs
config.py           # target column, feature lists, colors: edit this first
data_loader.py      # loads data/nutrition_data.csv, or demo data if missing
theme.py            # CSS + Plotly theme (light, subtle)
tabs/
  overview.py
  eda.py
  model.py
  clustering.py
data/               # put nutrition_data.csv here
.streamlit/config.toml
requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Use your own data

1. Save your dataset as `data/nutrition_data.csv`.
2. In `config.py`, set `TARGET` to your binary outcome column and edit `FDA_LABEL_FEATURES` / `OTHER_FEATURES` to match your column names. Missing columns are skipped automatically.
3. Search the code for `TODO` to find the text placeholders (data source, takeaways, interpretation).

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
