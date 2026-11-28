# Predictive Analytics Using Historical Data

**Thiranex Data Analytics Internship – Task 3**
Build a predictive model to forecast future sales trends using regression (Python, scikit-learn).

## Dataset
`historical_sales.csv` – 60 months (Jan 2021 – Dec 2025) of monthly sales.
> Simulated data with trend + seasonality, including 3 missing values and 1 outlier to practise cleaning. To use real data, replace the data-creation block with `pd.read_csv("your_file.csv")` (columns: `Date`, `Sales`).

## Steps
1. **Clean & preprocess** – detect outliers (IQR rule), set them to missing, fill missing values with linear interpolation
2. **EDA** – trend and monthly seasonality charts
3. **Feature engineering** – time index, month sin/cos (seasonality), Q4 flag
4. **Models** – Linear Regression, Ridge, Random Forest, Gradient Boosting
5. **Evaluation** – time-based split (train: first 48 months, test: last 12 months); metrics MAE, RMSE, R², MAPE
6. **Forecast** – best model refit on all data, forecasts next 12 months with 95% interval

## Model Results (test = last 12 months)
| Model | MAE | RMSE | R² | MAPE % |
|---|---|---|---|---|
| **Linear Regression** | 7,897 | 9,810 | 0.884 | 3.9 |
| Ridge Regression | 8,959 | 10,954 | 0.855 | 4.4 |
| Gradient Boosting | 20,282 | 22,600 | 0.383 | 9.5 |
| Random Forest | 25,176 | 27,468 | 0.088 | 12.0 |

**Best model: Linear Regression** (R² = 0.88, ~3.9% error). Tree models (Random Forest, Gradient Boosting) cannot extrapolate beyond the sales range seen in training, so they under-predict when there is a steady upward trend.

## Forecast (2026)
Forecast total sales for 2026 ≈ **27.1 lakh**, about 10% higher than 2025 (24.6 lakh). Peak months: May–July; Q4 shows a seasonal festive lift.

## Insights
- Sales grow steadily every year (strong upward trend).
- Clear seasonality: a mid-year peak plus a Q4 lift.
- Simple, interpretable models beat complex ones when trend dominates.

## Files
- `predictive_analytics.py` – full code
- `historical_sales.csv`, `forecast_2026.csv`, `model_comparison.csv`
- `charts/` – history & seasonality, model comparison, forecast

## How to run
```
pip install pandas numpy scikit-learn matplotlib seaborn
python predictive_analytics.py
```
