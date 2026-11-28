"""
Predictive Analytics Using Historical Data - Thiranex Data Analytics Internship (Task 3)
Forecast future monthly sales using regression models (scikit-learn).
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUT = os.path.dirname(os.path.abspath(__file__))
CH = f"{OUT}/charts"; os.makedirs(CH, exist_ok=True)
sns.set_theme(style="whitegrid")
rng = np.random.default_rng(7)

# ---------- 1. Historical data (5 years of monthly sales; replace with your own CSV if needed) ----------
dates = pd.date_range("2021-01-01", periods=60, freq="MS")
t = np.arange(60)
season = 1 + 0.25*np.sin(2*np.pi*(dates.month-3)/12) + np.where(dates.month.isin([10,11,12]), 0.15, 0)
sales = (100000 + 1800*t) * season + rng.normal(0, 4000, 60)
df = pd.DataFrame({"Date": dates, "Sales": sales.round(2)})
# add a few realistic data problems to clean
df.loc[[8, 25, 41], "Sales"] = np.nan
df.loc[33, "Sales"] = df.loc[33, "Sales"] * 3          # outlier
df.to_csv(f"{OUT}/historical_sales.csv", index=False)

# ---------- 2. Clean & preprocess ----------
print("Missing before:", df.Sales.isna().sum())
df = df.set_index("Date")
q1, q3 = df.Sales.quantile([.25, .75]); iqr = q3 - q1
outliers = (df.Sales > q3 + 3*iqr) | (df.Sales < q1 - 3*iqr)
print("Outliers found:", int(outliers.sum()))
df.loc[outliers, "Sales"] = np.nan
df["Sales"] = df.Sales.interpolate(method="linear")
print("Missing after:", df.Sales.isna().sum())
df = df.reset_index()

# ---------- 3. EDA ----------
fig, ax = plt.subplots(2, 1, figsize=(11, 8))
ax[0].plot(df.Date, df.Sales, marker="o", ms=3); ax[0].set_title("Monthly Sales (2021-2025)")
sns.boxplot(data=df.assign(Month=df.Date.dt.month), x="Month", y="Sales", ax=ax[1], color="#93c5fd")
ax[1].set_title("Seasonality: Sales by Month")
plt.tight_layout(); plt.savefig(f"{CH}/01_history_seasonality.png", dpi=130); plt.close()

# ---------- 4. Feature engineering ----------
def features(d):
    X = pd.DataFrame(index=d.index)
    X["t"] = (d.Date.dt.year - 2021) * 12 + d.Date.dt.month - 1
    X["month_sin"] = np.sin(2*np.pi*d.Date.dt.month/12)
    X["month_cos"] = np.cos(2*np.pi*d.Date.dt.month/12)
    X["is_q4"] = d.Date.dt.month.isin([10, 11, 12]).astype(int)
    return X

X, y = features(df), df.Sales
split = len(df) - 12                       # last 12 months = test set (time-based split)
Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]

# ---------- 5. Train & evaluate ----------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}
rows, preds = [], {}
for name, m in models.items():
    m.fit(Xtr, ytr); p = m.predict(Xte); preds[name] = p
    rows.append([name, mean_absolute_error(yte, p), np.sqrt(mean_squared_error(yte, p)),
                 r2_score(yte, p), np.mean(np.abs((yte - p) / yte)) * 100])
res = pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "R2", "MAPE_%"]).round(3).sort_values("RMSE")
print(res.to_string(index=False)); res.to_csv(f"{OUT}/model_comparison.csv", index=False)
best = res.iloc[0].Model; print("Best model:", best)

plt.figure(figsize=(11, 5))
plt.plot(df.Date[:split], ytr, label="Train", color="gray")
plt.plot(df.Date[split:], yte, label="Actual (test)", color="black", marker="o")
for n, p in preds.items(): plt.plot(df.Date[split:], p, "--", label=n)
plt.title("Model Comparison on Last 12 Months"); plt.legend(); plt.tight_layout()
plt.savefig(f"{CH}/02_model_comparison.png", dpi=130); plt.close()

# ---------- 6. Forecast next 12 months with best model (refit on all data) ----------
final = models[best].fit(X, y)
fdates = pd.date_range(df.Date.iloc[-1] + pd.offsets.MonthBegin(1), periods=12, freq="MS")
fdf = pd.DataFrame({"Date": fdates}); fX = features(fdf)
fdf["Forecast_Sales"] = final.predict(fX).round(2)
resid_sd = np.std(yte - preds[best])
fdf["Lower_95"] = (fdf.Forecast_Sales - 1.96*resid_sd).round(2)
fdf["Upper_95"] = (fdf.Forecast_Sales + 1.96*resid_sd).round(2)
fdf.to_csv(f"{OUT}/forecast_2026.csv", index=False); print(fdf.to_string(index=False))

plt.figure(figsize=(11, 5))
plt.plot(df.Date, y, label="Historical", color="#2563eb")
plt.plot(fdf.Date, fdf.Forecast_Sales, label=f"Forecast ({best})", color="#dc2626", marker="o")
plt.fill_between(fdf.Date, fdf.Lower_95, fdf.Upper_95, color="#dc2626", alpha=.15, label="95% interval")
plt.title("Sales Forecast - Next 12 Months"); plt.legend(); plt.tight_layout()
plt.savefig(f"{CH}/03_forecast.png", dpi=130); plt.close()

print("Total forecast 2026:", round(fdf.Forecast_Sales.sum()), "| 2025 actual:", round(y[-12:].sum()))
