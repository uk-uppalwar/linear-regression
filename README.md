# linear-regression
Predicting medical insurance charges using Linear Regression in Python, with data cleaning, outlier removal, VIF check, and model evaluation
# Logistic Regression: Bank Term Deposit Prediction

This project predicts whether a bank customer will subscribe to a term deposit (`y` = yes/no) using **Logistic Regression**. It uses the Bank Marketing dataset.

## Project Files

- `LOgistic_Regg_28-11-26.ipynb` : the full notebook with code and outputs
- `bank-additional-full.csv` : the dataset

## Steps Followed

1. Loaded the dataset (semicolon separated)
2. Checked and removed null values
3. Checked and removed duplicate rows
4. Checked outliers using box plots
5. Converted text columns to numbers using Label Encoding
6. Split the data into 80% training and 20% testing
7. Trained a Logistic Regression model
8. Evaluated the model using accuracy, precision and a confusion matrix

## Tools Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## How to Run

1. Download or clone this repository
2. Install the libraries: `pip install pandas numpy matplotlib seaborn scikit-learn`
3. Open the notebook in Jupyter Notebook or Google Colab
4. Run all the cells (keep the CSV file in the same folder as the notebook)

## Author

uk-uppalwar
