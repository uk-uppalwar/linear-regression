# Insurance Charges Prediction with Linear Regression

This project demonstrates a machine-learning workflow for predicting personal
medical insurance charges from customer attributes. It uses a
`LinearRegression` model and evaluates predictions with R², mean absolute error
(MAE), mean squared error (MSE), and root mean squared error (RMSE).

## Dataset

Place the dataset at `data/insurance.csv`. The example expects a CSV with a
`charges` target column and input columns such as `age`, `sex`, `bmi`,
`children`, `smoker`, and `region`. Update the target or file path in the
example if your dataset uses different names.

## Setup

Use Python 3.9 or later, then install the required packages:

```bash
python -m pip install pandas numpy scikit-learn statsmodels
```

## Workflow

The workflow below splits the data before learning imputation and encoding
values. IQR filtering is applied to the numeric predictors in the training
data only; this avoids dropping valid evaluation examples or filtering on the
target. The held-out test set remains untouched for a fair evaluation.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Load data and separate the target.
df = pd.read_csv("data/insurance.csv")
df = df.dropna(subset=["charges"])
X = df.drop(columns="charges")
y = df["charges"]

# Split before learning preprocessing values to avoid test-data leakage.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Identify numeric and categorical predictor columns.
numeric_columns = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_columns = X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

# Fill missing numeric values with training medians and categorical values
# with training modes; reuse those values for the test set.
numeric_medians = X_train[numeric_columns].median()
X_train.loc[:, numeric_columns] = X_train[numeric_columns].fillna(numeric_medians)
X_test.loc[:, numeric_columns] = X_test[numeric_columns].fillna(numeric_medians)

categorical_modes = {}
for column in categorical_columns:
    modes = X_train[column].mode()
    fill_value = modes.iloc[0] if not modes.empty else "Unknown"
    categorical_modes[column] = fill_value
    X_train.loc[:, column] = X_train[column].fillna(fill_value)
    X_test.loc[:, column] = X_test[column].fillna(fill_value)

# Remove training rows with numeric predictor outliers using the IQR rule.
keep_rows = pd.Series(True, index=X_train.index)
for column in numeric_columns:
    q1 = X_train[column].quantile(0.25)
    q3 = X_train[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    keep_rows &= X_train[column].between(lower_bound, upper_bound)
X_train = X_train.loc[keep_rows]
y_train = y_train.loc[keep_rows]

# Label-encode categorical predictors. OrdinalEncoder also safely handles
# categories found only in the test set.
encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)
if categorical_columns:
    X_train.loc[:, categorical_columns] = encoder.fit_transform(
        X_train[categorical_columns]
    )
    X_test.loc[:, categorical_columns] = encoder.transform(
        X_test[categorical_columns]
    )

# Check multicollinearity among the training predictors.
X_train = X_train.astype(float)
vif = pd.DataFrame(
    {
        "feature": X_train.columns,
        "VIF": [
            variance_inflation_factor(X_train.values, index)
            for index in range(X_train.shape[1])
        ],
    }
)
print("Variance Inflation Factors:")
print(vif.sort_values("VIF", ascending=False).to_string(index=False))

# Train the model and evaluate it on the untouched test set.
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test.astype(float))

mse = mean_squared_error(y_test, y_pred)
print(f"R²:   {r2_score(y_test, y_pred):.4f}")
print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE:  {mse:.2f}")
print(f"RMSE: {np.sqrt(mse):.2f}")
```

## Interpreting the results

- **R²** measures the proportion of target variance explained by the model.
- **MAE** is the average absolute prediction error, in the same units as
  `charges`.
- **MSE** is the average squared prediction error; larger errors receive more
  weight.
- **RMSE** is the square root of MSE and is in the same units as `charges`.
- **VIF** indicates how strongly each predictor is linearly explained by the
  other predictors. High or infinite VIF values can indicate multicollinearity;
  investigate those predictors before interpreting individual coefficients.

Ordinal/label encoding gives categorical values numeric codes, which implies an
ordering that may not be meaningful. For nominal categories such as `region`,
one-hot encoding may be a better modeling choice; label encoding is used here
to demonstrate the requested workflow.
