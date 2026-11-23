# E-mail Campaign A/B Test & Uplift Analysis

Did an e-mail campaign actually change customer behaviour? Which e-mail worked better, for whom, and who should we e-mail next time?

This project analyses a **randomised e-mail experiment with 64,000 customers** end to end: test health checks, A/B/n statistics, incrementality, segment-level effects, power analysis, uplift modelling and customer segmentation. It ends in an interactive **Streamlit app**.

**Live demo:** _add your Streamlit Cloud link here_

![Lift with confidence intervals](reports/figures/lift_ci.png)

## The experiment

Customers who bought in the last 12 months were randomly assigned to three groups. Outcomes were tracked for two weeks.

| Group | Received |
| --- | --- |
| Mens E-Mail | an e-mail featuring men's merchandise |
| Womens E-Mail | an e-mail featuring women's merchandise |
| No E-Mail | nothing (control / holdout) |

Data: Kevin Hillstrom, *MineThatData E-Mail Analytics and Data Mining Challenge* (2008).

## What the analysis covers

| Step | Methods |
| --- | --- |
| Test health | Sample ratio mismatch (chi-square), covariate balance |
| Campaign results | Two-proportion z-tests, 95% confidence intervals, Bonferroni correction |
| Spend | Welch's t-test and bootstrap confidence intervals (spend is highly skewed) |
| Incrementality | Extra visits, purchases and revenue per 10,000 e-mails vs the holdout |
| Who responds | Lift by product line, channel, area, recency and customer tenure |
| Test planning | Minimum detectable effect and sample size calculator |
| Targeting | Uplift modelling (T-learner, gradient boosting), Qini curve, uplift deciles |
| Customer segments | K-means clustering with elbow and silhouette checks |

## Key findings

_Run the notebook, then summarise the results here in 3–5 bullet points, for example:_

- Which e-mail drove the biggest lift in visits, conversions and spend, with confidence intervals.
- Which customer groups responded most.
- How much of the effect we keep by e-mailing only the top X% by predicted uplift.
- How many customers the next test would need to detect a realistic conversion lift.

## Project structure

```
├── app/streamlit_app.py          # interactive explorer
├── notebooks/01_email_campaign_analysis.ipynb
├── src/
│   ├── data.py                   # load and clean the dataset
│   ├── abtest.py                 # SRM, z-tests, t-tests, bootstrap, power
│   ├── uplift.py                 # T-learner, Qini curve, decile analysis
│   └── segmentation.py           # K-means customer segments
├── tests/test_abtest.py          # unit tests for the statistics
├── data/                         # hillstrom.csv is downloaded here
└── reports/figures/              # charts saved by the notebook
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Analysis (downloads the data on first run)
jupyter notebook notebooks/01_email_campaign_analysis.ipynb

# 2. App
streamlit run app/streamlit_app.py

# 3. Tests
pytest
```

## Tools

Python · pandas · NumPy · SciPy · scikit-learn · Matplotlib · Seaborn · Plotly · Streamlit
