# Sales Forecasting with Linear Regression — End-to-End ML Project

**Target:** Predict daily sales using store, weather, promotion, and history features  
**Model type:** Linear regression  
**Domain:** Retail / sales forecasting  
**Dataset:** 18k+ daily rows with missing values, duplicates, and standardization work  
**Goal:** Learn cleaning, scaling, transforming, encoding, and regression

---

## Why this project is good for learning

Sales forecasting is one of the easiest ways to understand linear regression because it feels familiar:

- stores sell more on busy days,
- promotions can increase sales,
- weather can change customer behavior,
- and past sales help predict future sales.

This project is designed to teach:

- how to clean messy tabular data,
- how to standardize text,
- how to scale numeric columns,
- how to transform skewed values,
- and how to train a simple linear regression model.

---

## What the dataset represents

Each row is one day for one store.

The dataset includes:

- store information,
- weather,
- promotion details,
- holiday and weekend flags,
- inventory and staff signals,
- lagged sales values,
- and the sales target.

Think of it like a store manager saying:
"Here is everything I know about today. Please guess how much money we will make."

---

## Dataset file

- `data/raw/sales_forecasting.csv`

---

## Main columns

### Store and date
- `date`
- `store_id`
- `store_name`
- `region`
- `city`
- `store_type`
- `channel`
- `product_category`
- `promotion_type`
- `holiday_name`
- `weather_event`
- `day_of_week`
- `month`
- `quarter`
- `season`
- `is_weekend`
- `is_holiday`
- `local_event_flag`
- `weather_alert_flag`

### Business and weather features
- `store_size_sqft`
- `employees_on_shift`
- `foot_traffic`
- `ad_spend_usd`
- `discount_pct`
- `competitor_price_index`
- `temperature_c`
- `humidity_pct`
- `rainfall_mm`
- `inventory_level`
- `stockout_flag`
- `customer_rating`
- `return_rate_pct`

### Derived features and target
- `gross_margin_pct`
- `profit_amount`
- `units_sold`
- `basket_size`
- `return_on_ad_spend`
- `sales_lag_1`
- `sales_lag_7`
- `sales_lag_30`
- `sales_amount_usd`

---

## Why the data is realistic

The numbers are not random.
They follow patterns that people actually see in stores:

- weekends can be different from weekdays,
- holidays can change demand,
- promotions often increase sales,
- weather can influence shopping behavior,
- and past sales matter a lot.

That makes it a good practice dataset for regression.

---

## Data issues you should fix

This dataset is intentionally messy so you can learn data preparation.

### Missing values
Some numeric columns have blanks:

- `foot_traffic`
- `ad_spend_usd`
- `inventory_level`
- `customer_rating`
- `temperature_c`
- `humidity_pct`
- `rainfall_mm`
- `competitor_price_index`
- `sales_lag_1`
- `sales_lag_7`
- `sales_lag_30`

### Standardization needed
Some text columns are intentionally inconsistent:

- `region`: `Northeast`, `northeast`, `NORTHEAST`
- `store_type`: `Urban`, `urban`, `SUBURBAN`
- `channel`: `Online`, `online`, `in_store`, `Pickup`
- `promotion_type`: `Discount`, `discount`, `BOGO`, `bundle`
- `season`: `winter`, `WINTER`, `Summer`, `fall`

### Duplicates
A small batch of duplicated rows is included on purpose.

---

## Beginner cleaning steps

### Step 1: Load the data

```python
import pandas as pd
df = pd.read_csv("data/raw/sales_forecasting.csv")
```

### Step 2: Parse the date

```python
df["date"] = pd.to_datetime(df["date"])
```

### Step 3: Standardize text

```python
def clean_text(x):
    return str(x).strip().lower().replace("_", " ")

for col in ["region", "store_type", "channel", "promotion_type", "season"]:
    df[col] = df[col].apply(clean_text)
```

### Step 4: Fix missing values

- fill with median
- or fill by store
- or interpolate by time

### Step 5: Remove duplicates

```python
df = df.drop_duplicates()
```

---

## What is standardization?

Standardization means making the text look the same.

Example:

- `Online`
- `online`
- `ONLINE`
- `online `

All of these should become one clean version, like `online`.

Why this matters:
- if the same thing is written in many ways, the model gets confused
- cleaning makes categories easier to use

---

## What is scaling?

Scaling means putting numbers on a similar size.

Example:

- `ad_spend_usd` may be in thousands
- `discount_pct` may be between 0 and 30
- `temperature_c` may be between -10 and 40

If you do not scale, big numbers can dominate the model.

Common scaling methods:

- StandardScaler
- MinMaxScaler

For linear regression, scaling helps especially when you use regularization later.

---

## What is transforming?

Transforming means changing the shape of a number so it is easier to learn.

Example:

- `ad_spend_usd` might be very skewed
- `foot_traffic` might have some giant values
- `sales_amount_usd` can also be skewed

A common transform is:

```python
import numpy as np
df["ad_spend_log"] = np.log1p(df["ad_spend_usd"])
df["sales_log"] = np.log1p(df["sales_amount_usd"])
```

Why this helps:
- it can make the data look more balanced
- it can make linear regression work better

---

## Features to engineer

Use these helpful features:

- `day_of_week`
- `month`
- `quarter`
- `season`
- `is_weekend`
- `is_holiday`
- `promo_discount_pct`
- `weather flags`
- `sales_lag_1`
- `sales_lag_7`
- `sales_lag_30`
- `rolling_7d_sales`
- `rolling_30d_sales`

---

## Simple modeling plan

1. clean the data
2. build features
3. encode categories
4. scale numeric columns
5. train linear regression
6. check errors
7. compare with a baseline

---

## Baseline idea

Before training linear regression, try a simple rule:

- predict today’s sales using yesterday’s sales

If your model cannot beat that, you need better features or cleaner data.

---

## What linear regression is

Linear regression tries to draw a best-fit line.

In kid words:
- it looks at input clues,
- gives each clue a weight,
- and adds them together to make a prediction.

It is simple, fast, and very useful for learning.

---

## Pros and cons of linear regression

### Pros
- easy to understand
- fast to train
- good baseline model
- easy to explain in interviews

### Cons
- only models mostly straight-line relationships
- can struggle with complex patterns
- sensitive to outliers and bad scaling

---

## Why this project is good for interviews

Recruiters like it because it shows you can:

- clean messy data,
- handle time-based features,
- use scaling and transforms,
- train a regression model,
- and explain results simply.

---

## Suggested folder structure

```
sales_forecasting/
├── data/
│   └── raw/
│       └── sales_forecasting.csv
├── README.md
├── LEARNING_GUIDE.md
├── train_linear_regression.py
└── requirements.txt
```

---

## Final note

This project is synthetic and made for practice.
It should help you learn the full path from raw data to a simple linear regression model.
