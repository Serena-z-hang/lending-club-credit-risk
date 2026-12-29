# Credit Default Risk Modeling on Lending Club Loans

**Business question:** If a consumer lender could approve only part of its applicants, which ones should it approve, and what is the trade-off between approval volume and bad debt?

This project builds credit default models on 589K Lending Club loans, compares them with Lending Club's own risk grades, and turns model scores into approval-policy decisions.

**Tools:** SQL (DuckDB), Python (pandas, NumPy, scikit-learn, matplotlib), Google Colab

---

## Data

- Source: [Lending Club loan data on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (accepted and rejected applications, 2007–2018)
- Sample: **36-month loans issued 2012–2015** with a final outcome (Fully Paid or Charged Off), so every loan in the sample has had time to finish. Later loans were excluded to avoid right-censoring.
- **589,488 loans**, overall default (Charged Off) rate **14.03%**
- Data is not included in this repo. The notebook downloads it with the Kaggle API.

## Approach

1. **SQL data pipeline (DuckDB):** read the 1.6 GB CSV, cast types, filter the sample, and define the default label.
2. **Leakage control:** only used information known at application time. Post-origination fields such as total payments and recoveries were excluded.
3. **Exploratory analysis:** default rate by year, grade, FICO band, loan purpose, and missing employment length.
4. **Feature engineering:** payment-to-income and loan-to-income ratios, credit history length, and a missing-value flag for employment length.
5. **Time-based split:** trained on 2012–2014 loans (306,462; default rate 13.25%) and tested on 2015 loans (283,026; default rate 14.89%) to mimic deploying a model on future applicants.
6. **Models:** logistic regression and histogram gradient boosting, each with two feature sets:
   - **Model A:** borrower information only, without Lending Club's grade or interest rate
   - **Model B:** adds Lending Club's grade and interest rate
7. **Evaluation:** AUC and KS on the 2015 test set, benchmarked against ranking by Lending Club's sub-grade alone.
8. **Business analysis:** approval-policy simulation, calibration, population stability (PSI), and a comparison with rejected applicants.

## Key Findings

### Exploratory analysis
- Default rate rises steadily from grade A (5.45%) to grade G (40.17%), and falls from about 19.7% in the lowest FICO decile (662–667) to about 5.9% in the highest (737+).
- Small business loans had the highest default rate (22.51%) and credit card refinancing the lowest (11.71%).
- Applicants who left employment length blank defaulted at **20.52%** vs. **13.62%** for those who filled it in, so missingness itself is a risk signal and was kept as a feature.

### Model performance (2015 test set)

| Model | Features | AUC | KS |
|---|---|---|---|
| Logistic regression | A: borrower info only | 0.6835 | 0.2672 |
| Gradient boosting | A: borrower info only | 0.6763 | 0.2541 |
| Logistic regression | B: + LC grade and rate | 0.6894 | 0.2769 |
| Gradient boosting | B: + LC grade and rate | **0.6940** | **0.2817** |
| Benchmark | LC sub-grade ranking only | 0.6787 | 0.2619 |

- Using borrower information alone, logistic regression slightly outperformed Lending Club's own sub-grade ranking.
- Adding Lending Club's grade and rate improved AUC by about 0.015 over the sub-grade benchmark.
- Gradient boosting added little over logistic regression (and was worse without LC grades), so the simpler, more interpretable model is a reasonable choice.

### Most important risk drivers (permutation importance)
Payment-to-income ratio, FICO score, loan-to-income ratio, debt-to-income ratio, and credit inquiries in the last 6 months. Two of the top three are engineered ratio features: whether a borrower can afford the payment matters more than the loan amount itself.

### Approval policy simulation

| Approval rate | Bad rate | Defaulted principal | Approved principal |
|---|---|---|---|
| 100% | 14.89% | $524.5M | $3,624.3M |
| 90% | 13.13% | $417.6M | $3,281.7M |
| 80% | 11.85% | $340.5M | $2,957.5M |
| 70% | 10.67% | $273.2M | $2,631.7M |

Approving only the safest 80% of applicants reduced defaulted principal by about **35% ($184M)** while reducing approved volume by about **18%**.

The trade-off: at an 80% approval rate, each default avoided also rejects 2.70 good loans on average (2.26 at 90%, 3.38 at 60%). The right threshold depends on the average loss of a default compared with the average profit of a good loan.

### Calibration and stability
- The model's ranking held up: actual default rates rose in every decile, from 3.60% to 30.69%.
- However, it **under-predicted** the 2015 default rate (13.24% predicted vs. 14.89% actual), most in the riskiest deciles.
- Score PSI between training and test populations was **0.0002**, so the applicant mix barely changed. The higher defaults came from similar borrowers defaulting more often, not from a different population.
- Implication: monitoring population stability alone would miss this. A deployed model should also track realized default rates and be recalibrated with recent data, especially if used for pricing.

### Selection bias
Rejected applications from 2012–2015 (about 3.2M) had a median risk score of 642 and median DTI of 19.4%, compared with 687 and 17.3% for the approved loans in this sample. The model was trained only on approved borrowers and should not be applied directly to the kind of applicants who were rejected. (The rejected file's risk score may not use exactly the same scale as FICO, and it covers all loan terms, so this is a directional comparison.)

## Limitations
- Losses are measured as defaulted principal, without recoveries, interest income, or funding costs.
- Only approved loans are used for training (no reject inference).
- Only 36-month loans issued 2012–2015 are analyzed.

## How to Run
1. Open `lending_club_credit_risk.ipynb` in Google Colab.
2. Add your Kaggle credentials as Colab secrets named `KAGGLE_USERNAME` and `KAGGLE_KEY` (key icon in the left sidebar), with notebook access turned on.
3. Run all cells (about 10–15 minutes).
