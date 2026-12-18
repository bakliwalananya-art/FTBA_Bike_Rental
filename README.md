# Bike Rental Demand Forecasting & AI Marketing Agent – Dashboard

Interactive Streamlit dashboard for the MBA project: hourly/daily bike demand forecasting (UCI Bike Sharing
Dataset, Capital Bikeshare, Washington D.C., 2011–2012) integrated with a Make.com AI marketing agent.

## What the dashboard shows

| Tab | What you can do |
|---|---|
| Overview | Headline KPIs, current alert status, Make.com route, last 60 days + 7-day forecast |
| Historical data | Filter by date range, daily/weekly/monthly view, total vs registered vs casual riders, monthly 2011 vs 2012, download data |
| Trends & seasonality | Hour × weekday heatmap, working-day vs weekend profile, season and weather box plots, STL decomposition |
| Model comparison | MAE / RMSE / MAPE / WAPE / MdAPE for 4 models, hold-out actual vs forecast, forecast errors |
| Forecasts | 15-day hourly forecast (heatmap, daily totals, peak hour) and 7-day daily forecast with 95% intervals |
| Alerts & conditions | ±10% trigger gauge, rule-by-rule status, reliability check, human-approval flag, what-if thresholds |
| AI agent | Latest AI marketing plan and approval status from the Make.com `Marketing_Log` sheet, plus the facts sent to the agent |

## Files

```
app.py                              the dashboard
requirements.txt                    Python packages
.streamlit/config.toml              light theme (optional)
.gitignore                          keeps secrets out of GitHub
data/hour.csv                       UCI hourly data
data/Bike_Forecasting_Results.xlsx  outputs from the Colab notebook
```

## Upload to GitHub

1. Sign in at github.com → **New repository** → name it `bike-demand-dashboard` → **Public** → **Create repository**.
2. Click **uploading an existing file**.
3. Drag in `app.py`, `requirements.txt`, `README.md`, `.gitignore` and the **data** folder.
4. For the theme (optional): click **Add file → Create new file**, type `.streamlit/config.toml` as the name,
   paste the contents of that file and commit. (Hidden folders are often skipped by drag-and-drop.)
5. Click **Commit changes**.

## Deploy on Streamlit Community Cloud (free)

1. Go to share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `<your-username>/bike-demand-dashboard` · Branch: `main` · Main file path: `app.py`.
4. Click **Deploy**. The first build takes 2–3 minutes; you get a shareable `…streamlit.app` link.

## Connect the AI agent output (optional)

The **AI agent** tab reads the `Marketing_Log` sheet that Make.com writes to. Two ways:

- **Upload:** in Google Sheets, open the `Marketing_Log` tab → **File → Download → CSV**, then upload it in the tab.
- **Live link:** **File → Share → Publish to web** → choose the `Marketing_Log` tab and **Comma-separated values (.csv)**
  → **Publish** → copy the link. In Streamlit Cloud open the app's **⋮ → Settings → Secrets** and add:

  ```toml
  MARKETING_LOG_CSV_URL = "https://docs.google.com/spreadsheets/d/e/....../pub?gid=0&single=true&output=csv"
  ```

  Publishing makes that tab readable by anyone with the link – it holds only marketing-plan text, but do not
  publish sheets with personal data. Locally, put the same line in `.streamlit/secrets.toml` (never commit it).

## Update the data after a new Colab run

Re-export `Bike_Forecasting_Results.xlsx` from the notebook, replace the file in `data/` on GitHub
(**Add file → Upload files**), commit, and Streamlit Cloud redeploys automatically.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

Forecasts are estimates with uncertainty, not guarantees. The hourly model flattens after the first days and its
95% interval widens quickly; the December hold-out includes Christmas, which inflates MAPE. All marketing actions
require manager approval.

Data: Fanaee-T, H. & Gama, J. (2013). Bike Sharing Dataset. UCI Machine Learning Repository.
