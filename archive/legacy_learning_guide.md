# Learning Guide: Linear Regression for Sales Forecasting

This guide explains the important ideas in a very simple way.

---

## 1. What are we trying to do?

We want to guess how much money a store will make on a day.

The answer is called the **target**.

In this project, the target is:

- `sales_amount_usd`

---

## 2. What is regression?

Regression means predicting a number.

Examples:

- how many dollars in sales?
- how hot will it be?
- how much rain will fall?

That is different from classification, where the answer is a category like yes/no.

---

## 3. Why linear regression?

Linear regression is a beginner-friendly model.

It tries to fit the best straight-line relationship between inputs and the target.

Simple idea:

> "If I know the weather, promotions, and past sales, can I guess the next sales number?"

---

## 4. Why do we clean the data?

Real data is usually messy.

It may have:

- blanks,
- duplicates,
- mixed capitalization,
- strange spelling,
- or missing numbers.

Cleaning helps the model learn better.

---

## 5. What is standardization?

Standardization means making text look the same.

Example:

- `Online`
- `online`
- `ONLINE`
- `online_`

We want one clean version.

### Pros
- reduces confusion
- makes categories easier to encode

### Cons
- it takes time to write cleaning rules

---

## 6. What is scaling?

Scaling means making numbers live on a similar size.

Imagine one feature is:

- `ad_spend_usd = 5000`

and another is:

- `is_holiday = 0 or 1`

The large number can overpower the small one if we do not scale.

### Pros
- helps models learn more fairly
- useful for many machine learning methods

### Cons
- you must remember to fit the scaler on training data only

---

## 7. What is transforming?

Transforming means changing the shape of a number.

Some values are very stretched out.

Example:

- many stores spend a little on ads
- a few stores spend a lot

A log transform can help.

```python
import numpy as np
df["ad_spend_log"] = np.log1p(df["ad_spend_usd"])
```

### Pros
- can reduce extreme values
- can make patterns easier to learn

### Cons
- transformed values are harder to explain to beginners at first

---

## 8. What is one-hot encoding?

Computers do not understand words directly.

So we turn categories into 0s and 1s.

Example:

- `region = northeast`
- `region = south`
- `region = west`

Each gets its own column.

---

## 9. What are lag features?

Lag features are past values.

Examples:

- yesterday’s sales
- last week’s sales
- last month’s sales

These are very important in forecasting because the past often helps predict the future.

---

## 10. What is a baseline?

A baseline is a very simple prediction rule.

Example:

- predict today’s sales using yesterday’s sales

If your model does not beat the baseline, the model is not helpful yet.

---

## 11. What should you do first?

First:

1. load the CSV
2. inspect the columns
3. count missing values
4. clean the text
5. fill missing numbers
6. create new features
7. split by time
8. train linear regression

---

## 12. How should you split the data?

For forecasting, do not shuffle randomly.

Use time order:

- train on older dates
- validate on newer dates
- test on the newest dates

This is more realistic.

---

## 13. How do you know if the model is good?

Use error metrics:

- MAE: average absolute error
- RMSE: punishes bigger mistakes more
- R²: how much of the pattern the model explains

Lower error is usually better.

---

## 14. What is overfitting?

Overfitting means the model memorizes the training data too much.

It may do great on old data but badly on new data.

To avoid it:

- use a baseline
- use train/validation/test splits
- avoid too many useless features

---

## 15. What is underfitting?

Underfitting means the model is too simple.

It cannot learn the pattern well.

Linear regression can underfit if the real pattern is complex.

---

## 16. Why does this project look like real work?

Because it has:

- time series thinking
- cleaning
- scaling
- encoding
- feature engineering
- forecasting
- evaluation

That is what a real ML workflow looks like.

---

## 17. What should a beginner remember?

The most important idea is:

**Bad data makes bad models.**

So always clean first, then train.
