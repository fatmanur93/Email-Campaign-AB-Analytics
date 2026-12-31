# E-mail Campaign A/B Test & Uplift Analysis

Did an e-mail campaign actually change customer behaviour? Which e-mail worked better, for whom, and who should we e-mail next time?

This project analyses a **randomised e-mail experiment with 64,000 customers** end to end: test health checks, A/B/n statistics, incrementality, segment-level effects, power analysis, uplift modelling and customer segmentation. It ends in an interactive **Streamlit app**.

**Live app:** [nur-email-campaign.streamlit.app](https://nur-email-campaign.streamlit.app)

[![The Streamlit app: summary page](reports/figures/app_summary.png)](https://nur-email-campaign.streamlit.app)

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

**1. Both e-mails worked, and the Mens E-Mail worked best.** Per 10,000 e-mails, compared with sending nothing:

| | Extra visits | Extra purchases | Extra revenue (95% CI) |
| --- | --- | --- | --- |
| Mens E-Mail | 766 | 68 | $7,698 ($4,851 to $10,545) |
| Womens E-Mail | 452 | 31 | $4,244 ($1,690 to $6,799) |

![Lift in visit and conversion rate with 95% confidence intervals](reports/figures/lift_ci.png)

**2. The Womens E-Mail depends on what people buy.** It raised visits by 7.4 points among womenswear buyers, but by only 1.1 points among customers who had bought only menswear. The Mens E-Mail worked about equally well for both.

![Visit lift by product line bought last year](reports/figures/lift_by_product_line.png)

**3. Targeting helps for one e-mail and not the other.** E-mailing only the top half of customers by predicted uplift kept about 75% of the Womens E-Mail's extra visits, on average over ten train/test splits. For the Mens E-Mail it kept about 52%, which is no better than choosing at random.

![Targeting results for both e-mails on ten train/test splits](reports/figures/targeting_by_email.png)

**4. The test was large enough.** The groups were balanced (sample ratio check p = 0.90), and the test could detect a change of 0.21 points in the purchase rate.

## What I would do next

Send the Mens E-Mail by default, and the Womens E-Mail to womenswear buyers. Then test that mix against sending the Mens E-Mail to everyone, with about 26,000 customers per group to detect a 0.2-point change in purchases.

## Limits

- The data is from 2008 and covers one retailer, one campaign and two weeks.
- The product-line and targeting results came from exploring the data, so they need a new test before being used at scale.

## Inside the app

The app has seven tabs, and the results update with the filters on the left (channel, area, customer type, months since last purchase).

**Overview:** what each group received and how it behaved.

![The app: overview tab](reports/figures/app_overview.png)

**A/B results:** lift with 95% confidence intervals, and the effect per 10,000 e-mails.

![The app: A/B results tab](reports/figures/app_ab_results.png)

**Customer segments:** groups of similar customers, and how each group responded.

![The app: customer segments tab](reports/figures/app_customer_segments.png)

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
