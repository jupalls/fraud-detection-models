# Hybrid multi-engine fraud detection for e-commerce

Capstone project: Machine Learning and AI. This README covers the whole project in two parts:

1. **Initial report and exploratory data analysis (EDA):** cleaning, outliers, feature engineering, EDA and a baseline model. Notebook: [00_initial_report_eda_baseline.ipynb](notebooks/00_initial_report_eda_baseline.ipynb).

2. **Modeling and tuning:** 9 tuned models, a multi-engine blend, a rule and review layer, and the business impact. Notebooks: [01_business_understanding_eda_cleaning.ipynb](notebooks/01_business_understanding_eda_cleaning.ipynb), [02_feature_engineering_modeling.ipynb](notebooks/02_feature_engineering_modeling.ipynb) and [03_evaluation_business_impact.ipynb](notebooks/03_evaluation_business_impact.ipynb).

## Research question

Merchants that sell instantly delivered digital goods can lose money in two ways. A fraudulent order that gets through costs the order value plus a chargeback fee (\$15 to \$50). A genuine customer who is wrongly declined is a lost sale, and often a lost customer.

My question is: can a hybrid fraud detection system that combines several scoring models, rule-based decisions and behavioral (velocity) features catch more fraud than a single model, while keeping false declines and decision time low?

## Key summary

Fraud is rare in this data, about 3.5 of every 100 orders, so a system that approves everything looks 96% accurate while catching nothing. I tested whether several scoring models, working together with a few simple business rules and a human review step, could do better than a single model.

On transactions the models had never seen, the combined system stopped about 6 in 10 fraud attempts while wrongly declining 2.5% of genuine customers. An untuned model needed twice as many false declines to catch the same amount of fraud. Against no fraud screening at all, I estimate it saves about \$378k on 118k transactions, though that figure rests on cost assumptions I made (\$10 per wrongly declined customer, \$3 per manual review, \$25 chargeback fee) and should be checked with a real merchant's numbers.

What a business would need to decide:

How much a wrongly declined customer is worth. This one number moves the results more than any model choice.

How many people can review orders. More reviewers means more fraud caught, at a cost.

How often we need to retrain to figure out new patterns as the fraud patterns change over time, so the model gets worse over time if it is left alone.

The sections below give the technical detail.

## Data

I'm using the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset from Kaggle (provided by Vesta Corporation). It has 590,540 anonymized ecommerce card transactions, of which 3.5% are fraud. I joined the transaction file (394 columns) to the identity and device file (41 columns) on `TransactionID`. Only the training files have fraud labels, so I did not use the Kaggle test files.

The raw data is about 1.3 GB, so it is not in this repository. See how to the notebooks referencing following section at the end of this file "Running the notebooks" .

## Results at a glance

All results below come from the most recent 20% of transactions (118k rows), which no model saw while I was building and tuning.

| Approach | Fraud stopped | Genuine customers declined | Saved vs. no screening |
|---|---|---|---|
| One model, default threshold | 59% | 4.9% | $360k |
| Two models blended, 2% decline cap | 52% | 2.5% | $316k |
| Hybrid with review step and rules | 59% | 2.5% | $378k |

At the same false decline level as the blended models alone, the hybrid stops about 7 percentage points more fraud and saves 19% more ($378k against $316k). Compared with the default threshold model, it catches the same share of fraud with half the false declines. If the business can staff reviews for about 12% of orders instead of 2%, fraud stopped rises to 68% and savings to $404k. Tuning a single model to the same 2% cap, without the blend, stopped only 51% of fraud and saved $301k.

![Holdout results by decision strategy](images/strategy_comparison.png)

---

# Part 1: initial report and exploratory data analysis

## Key findings

Fraud is rare, 3.5% of transactions. A model that always says "not fraud" is about 96.5% accurate and catches nothing, so I use PR-AUC (average precision) instead of accuracy.

The data had few true duplicates (3 rows) but a lot of missing values. Missing values turned out to be informative. Transactions that have device and identity data are fraud 7.8% of the time, against 2.1% for those without it.

Outliers are useful here, so I kept them. Very small charges under \$10 are fraud 7 to 8% of the time, which looks like card testing. Cards linked to an unusually high number of addresses are about 3 times more likely to be fraud.

Behavior over time matters. When the same customer buys again within a minute, 9.2% of those transactions are fraud. After more than a day it is 2.0%.

No single variable decides fraud. Each categorical variable separates fraud only to a limited degree, and the strongest numeric correlation with fraud is only about 0.15. That points to a model that combines many variables.

A baseline Logistic Regression reaches a PR-AUC of 0.385 on the most recent 20% of transactions. A random guess scores 0.034. This is the number the later models have to beat.

## Data cleaning

**Duplicates.** There were no repeated IDs, but 3 rows were identical to an earlier row (same time, card and amount). I removed the 3 copies.

**Missing values.** 214 of the 434 columns are more than half empty, and no row is complete. I dropped the 12 columns that are more than 90% empty and kept the rest.

**Free text.** `DeviceInfo`, `id_30`, `id_31` and `id_33` hold thousands of different version strings, so I dropped them.

**Missingness as a signal.** Fraud is 7.8% when identity data is present and 2.1% when it is not. I added `has_identity` and `n_missing` features to keep that information.

**Imputation.** Gaps remain in most columns. I filled numeric columns with the median and text columns with "missing", calculated on the training period only.

**Invalid values.** There are no zero or negative amounts or distances. Six `D` columns have 45 negative cells in total. I kept them, since there are too few to matter and they are probably an anonymization effect.

**True/false flags.** `M1` to `M9` are stored as "T" and "F", so I converted them to 1 and 0.

I fit the imputation on the training period only, so nothing from the test period leaks into the model.

![Missing values](images/eda_missing_values.png)

## Outlier analysis

Transaction amount is heavily skewed to the right. The middle half of transactions fall between \$43 and \$125, but the largest is \$31,937. On the raw scale the IQR rule flags 11.3% of rows as outliers. After a log transform, a z-score rule flags only 0.9%.

I expected to remove some of these, but the outliers carry signal:

Fraud peaks below \$10 and is also above average between \$250 and \$1,000.

Outliers in the count features `C1` and `C2` are about 3 times more likely to be fraud.

Long-established accounts (outliers in `D1`, `D4` and `D10`) are much safer than average.

So I did not delete any outliers. I log-transformed the skewed variables, and for the linear baseline I capped values at the 0.1st and 99.9th percentiles of the training period.

![Amount outliers](images/eda_amount_outliers.png)
![Outliers by class](images/eda_outliers_by_class.png)

## Feature engineering

All behavioral features use only earlier transactions, which is the information a real-time system would have.

**Time of day.** `hour` and `day_of_week` come from `TransactionDT`. Fraud is over-represented in low-volume hours.

**Amount.** `log_amt` and `amt_cents` come from `TransactionAmt`. The log removes the skew. Odd cents make no difference (3.4% fraud against 3.6%).

**Email.** `P_email_provider` and `email_match` come from the email domains. When the purchaser and recipient domains match, 9.7% of transactions are fraud, against 2.2% when they don't.

**Missing values.** `has_identity` and `n_missing` come from the missingness itself. The most complete profiles have 8.2% fraud.

**Pseudo-customer.** `uid` combines `card1`, `addr1` and the account-open day into a rough customer ID. It is the basis for the velocity features below.

**Velocity.** `uid_secs_since_prev`, `uid_prior_txn_count`, `uid_amt_vs_prior_mean`, `uid_txn_count_today` and `card1_txn_count_today` are built from `uid`, `card1` and time. A repeat purchase within a minute is fraud 9.2% of the time.

The dataset also has 339 anonymized `V` columns. Many are near-copies of each other, so for the baseline I dropped the ones with a correlation above 0.95, which left 249.

![Engineered features](images/eda_engineered_features.png)

## Exploratory data analysis

**Categorical variables.** Product `C` is fraud 11.7% of the time, against 2.0% for product `W`. Credit cards are 6.7% against 2.4% for debit cards. Mobile devices are 10.2% against 6.5% for desktop. Protonmail and mail.com addresses stand out as very risky. Even so, no single category is decisive. Most transactions in the risky groups are still legitimate, so these variables help only in combination.

**Continuous variables.** Fraud has a wider spread of amounts. It concentrates on brand-new cards (`D1` = 0), and it has heavier tails in `C1` and `dist1`.

**Correlation with fraud.** The strongest numeric correlations are only about 0.15 (`card3`, `email_match`, `has_identity` and `n_missing`). Two of the top three, and the strongest negative one, are features I built myself. That was a good sign that the feature engineering was worth doing.

![Categorical fraud rates](images/eda_categorical_fraud_rates.png)
![Continuous variables by class](images/eda_continuous_by_class.png)
![Correlation with fraud](images/eda_target_correlation.png)

## Baseline model

**Metric.** I use PR-AUC (average precision). Accuracy is not useful here, because always predicting "not fraud" is 96.6% accurate on the test period. PR-AUC looks at precision and recall across every threshold. Precision is the share of flagged transactions that really are fraud, which relates to false declines. Recall is the share of all fraud that I catch, which relates to losses. A random model scores about 0.034 (the fraud rate) and a perfect one scores 1.0. I also report ROC-AUC, but it looks too optimistic when legitimate transactions outnumber fraud so heavily.

**Setup.** I split the data by time instead of at random, because a real system always predicts the future. The first 80% of the timeline (472k rows) is for training and the most recent 20% (118k rows) is for testing. The model is a Logistic Regression with balanced class weights, trained on 321 standardized and one-hot encoded features. I did not tune it, since this is only the baseline.

| Model | PR-AUC | ROC-AUC | Recall at 0.5 | Precision at 0.5 | Share flagged |
|---|---|---|---|---|---|
| Dummy (fraud rate) | 0.034 | 0.500 | 0% | n/a | 0% |
| Logistic Regression, train | 0.466 | 0.878 | 75.8% | 14.7% | 18.1% |
| Logistic Regression, test | 0.385 | 0.851 | 69.9% | 13.6% | 17.7% |

**Key takeways**

A test PR-AUC of 0.385 is about 11 times better than random.

The drop from 0.466 to 0.385 is partly overfitting, but mostly drift. Fraud patterns change over time, so a model trained on the early months does worse on the latest ones.

At the default 0.5 threshold, the model catches 70% of fraud but flags 17.7% of all transactions. That would decline roughly 16% of genuine customers, which is too many for a merchant.

A stricter threshold trades recall for precision. Catching 25% of fraud means flagging 1.3% of transactions, with 65% precision. Catching 50% means flagging 6.4%, with 27% precision. Picking a threshold in dollar terms is what Part 2 does.

The largest coefficients belong to the count features `C11` and `C14`, which are highly correlated with each other. I would not read individual coefficients as explanations.

![Baseline evaluation](images/eda_baseline_evaluation.png)

---

# Part 2: modeling and tuning

## Statistical checks

Before modeling, `01_business_understanding_eda_cleaning.ipynb` tests whether the patterns I saw in the charts could be chance.

**Amount.** The typical amount is about the same for fraud and legitimate transactions (median \$75.00 against \$68.50). The shape of the distribution does differ. Fraud is about 2.5 times as likely to be a tiny charge under \$10 (2.7% against 1.1%). So amount alone is not a fraud rule, but very small amounts are a useful signal.

**Categories.** Chi-square tests find that every categorical variable I tested is linked to fraud (p far below 0.001). With 590k rows almost any difference is significant, so I also looked at effect size (Cramér's V). It is weak for all of them, between about 0.03 and 0.17. No single variable is enough on its own, which is the reason for using models that combine many variables.

## Approach

**Validation.** Part 2 uses a three way chronological split: the first 70% of the timeline for training, the next 10% for validation (choosing thresholds and blend weights), and the most recent 20% as the final test set. I tuned hyperparameters with `GridSearchCV` and `TimeSeriesSplit(3)` on the most recent 150k training rows. All preprocessing (imputation, scaling, PCA, one-hot and frequency encoding) sits inside a scikit-learn `Pipeline`, so it is fitted on training data only.

**PCA for the `V` columns.** Instead of dropping near-duplicates as in the baseline,  I compressed the 339 `V` columns with PCA to about 60 components that keep 90% of their variance.

**Metric.** PR-AUC stays the main metric, for the same reasons as in Part 1. ROC-AUC is the secondary one. The decision threshold is then chosen from business cost, using three assumptions:

A missed fraud costs the transaction amount plus a \$25 chargeback fee.

A false decline costs \$10.

A manual review costs \$3.

These costs are my assumptions, not real merchant figures. The notebook includes a sensitivity check to show how the best threshold moves when they change.

## Models and tuning

| Model | Course module | Best settings | CV PR-AUC | Holdout PR-AUC |
|---|---|---|---|---|
| Gradient Boosting | M20 | learning rate 0.1, 63 leaves, min leaf 100 | 0.549 | 0.492 |
| Random Forest | M20 | 150 trees, unlimited depth | 0.507 | 0.479 |
| Bagging | M20 | 30 trees, depth 20, 60% samples | 0.466 | 0.383 |
| AdaBoost | M20 | depth-2 trees, learning rate 0.5 | 0.438 | 0.380 |
| Logistic Regression | M13 | L2, C = 1 | 0.418 | 0.334 |
| Decision Tree | M14 | depth 16, min leaf 50 | 0.381 | 0.365 |
| KNN (30k sample) | M12 | k = 75, distance-weighted | 0.367 | 0.313 |
| SGD Classifier | M15 | alpha 1e-4, elastic net | 0.297 | 0.142 |
| SVC (15k sample) | M16 | linear kernel, C = 0.1 | 0.293 | 0.193 |
| Dummy classifier | M16 | n/a | 0.035 | 0.034 |

KNN and SVC were trained on samples because they are too slow on the full data.

The tuned logistic regression scores 0.334 on the holdout, lower than the 0.385 baseline in Part 1. The two are not directly comparable. Part 2 trains on 70% of the timeline instead of 80%, uses the PCA-compressed `V` columns, and was tuned on a smaller sample. I did not test which of these differences matters most. The holdout period is the same in both, so the tree models' 0.49 is still a fair step up from either linear model.

![Cross-validated model comparison](images/cv_model_comparison.png)

## Evaluation and results

Full details are in [03_evaluation_business_impact.ipynb](notebooks/03_evaluation_business_impact.ipynb).

### Tree ensembles do best

Gradient Boosting and Random Forest beat the linear, distance and kernel models by huge margin. In my opinion fraud depends on interactions between product, device and card history, which trees handle better. Holdout scores are lower than validation scores (0.49 against 0.60 for Gradient Boosting), which is the same drift I saw in Part 1: fraud patterns keep changing.

![PR and ROC curves](images/pr_roc_curves.png)

### Blending the engines

I combined three engines (Logistic Regression, Random Forest and Gradient Boosting) with weights chosen on the validation period. The best weights were 0% Logistic Regression, 70% Random Forest and 30% Gradient Boosting. That blend gave the best holdout PR-AUC (0.507) and ROC-AUC (0.902). The weak linear model got no weight, so an equal vote would have hurt.

### Choosing the threshold

The cost-optimal threshold is far from 0.5. Minimizing pure cost picks 0.13, which would decline 8% of genuine customers on the validation period. I added a guardrail of at most 2% false declines, which raises the threshold to 0.26. That matches the unconstrained optimum if a false decline is valued at about \$50, so the guardrail works as an implicit customer lifetime value assumption.

![Cost vs threshold](images/cost_curve.png)

### Review tier and rules

Scores in a grey zone (0.21 to 0.26) go to manual review instead of being blocked or approved. This recovers fraud that the guardrail would otherwise let through. I also fitted a shallow decision tree to get readable rules. One example: "device and identity data present and the masked counting feature `C1` above 2.5" flags a segment where 41% of transactions are fraud, about 12 times the average.

I kept a candidate rule only if its hits were fraud often enough to pay for the review cost. All four candidates passed, but together they would need about 10% of transactions reviewed. Within a 2% review capacity, the email blocklist and a trusted-customer whitelist were selected. Every decision carries a reason code.

![Decision tree rules](images/rule_tree.png)

### Explainability

Shuffling one feature at a time on the holdout data and watching how much the score drops shows that the card-linked count features (`C1`, `C14`, `C13`, `C11`), the compressed Vesta features, amount and card and address IDs drive the Gradient Boosting model. My velocity features ranked only 32nd to 68th, so Vesta's own counters already capture most of that behavior. They still earn a place as explicit rules, because the customer velocity rule caught 12% of the fraud the model missed. The Logistic Regression coefficients can turn a single decision into per-feature reason codes, but since the `C` features are highly correlated, they have to be read as a group.

![Feature importance](images/feature_importance.png)

### Latency

Scoring one transaction on a single CPU thread takes 2.3 to 5.2 ms per model, including preprocessing. The policy layer adds under 1 ms. All three engines plus policy take about 10 ms, and the two engines that carry weight take about 7 ms. That fits the 10 to 20 ms target.

![Latency](images/latency.png)

## Findings and recommendations

Use a tiered decision system, not a single yes/no model: Blocking only the riskiest 4% of orders and sending a thin grey zone to human review stopped 59% of fraud while declining 2.5% of genuine customers. That saved an estimated \$378k on 118k transactions, 19% more than blocking alone.

Don't use the default 0.5 cutoff: The right threshold depends on what a false decline costs the business. My guardrail implies about \$50 of lost lifetime value per declined customer. Finance and customer experience teams should agree on this number, because it moves fraud capture between 52% and 90%.

Review capacity is the main lever: Each extra profitable rule needs analyst time. Growing review from 2% to about 12% of volume would lift fraud stopped from 59% to 68% and savings to \$404k, but the cost of the extra analysts has to be set against that.

Combine models by evidence, not equally: Blending the two tree models improved ranking quality. Giving the weaker linear model an equal vote did not.

Regular retraining required: Performance dropped between validation and holdout because fraud behavior changes. I would retrain at least monthly and monitor PR-AUC on newly confirmed fraud.

Keep decisions explainable: Reason codes such as "high model score", "blocklisted email domain" and "trusted customer" help with customer service conversations and audits.

## Limitations and next steps

The cost figures (\$10 false decline, \$3 review, \$25 chargeback fee) are assumptions and should be checked with finance and operations.

Run the hybrid policy in shadow mode, or as an A/B test against the current system, before it makes live decisions.

Move the policy to a rules engine such as Open Policy Agent, so risk teams can change thresholds without a code release.

Calibrate the scores (Platt or isotonic scaling), so that a score of 0.3 really means a 30% chance of fraud.

Add richer velocity features, such as rolling 1-hour and 24-hour counts per device and email, and customer-level aggregates of the strongest `C` and `D` features.

Try wider hyperparameter grids where the best value sat at the edge (KNN `k`, Logistic Regression `C`), and try LightGBM or XGBoost as challengers.

---

## Running the notebooks

1. Install the libraries with `pip install -r requirements.txt` (Python 3.11 or newer).
2. Download the competition data from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data) and unzip it into `data/ieee-fraud-detection/`.
3. Start Jupyter from the `notebooks/` folder, because the notebooks import helper functions from `src/fraud_utils.py`.
4. `00_initial_report_eda_baseline.ipynb` is standalone and takes about 2 minutes. For Part 2, run `01_business_understanding_eda_cleaning.ipynb`, `02_feature_engineering_modeling.ipynb` and `03_evaluation_business_impact.ipynb` in that order, since each one saves the inputs for the next. `02_feature_engineering_modeling.ipynb` takes about 45 minutes because of the grid searches.

## Repository layout

```
fraud-detection-capstone/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 00_initial_report_eda_baseline.ipynb          Part 1
│   ├── 01_business_understanding_eda_cleaning.ipynb  Part 2
│   ├── 02_feature_engineering_modeling.ipynb         Part 2
│   └── 03_evaluation_business_impact.ipynb           Part 2
├── src/
│   └── fraud_utils.py     helper functions: loading, features, pipeline, cost metrics, plots
├── images/                figures used in this README
├── models/                CV summaries (CSV); trained .joblib files are regenerated by 02_feature_engineering_modeling.ipynb
└── data/                  not committed (1.3 GB), see above
```
