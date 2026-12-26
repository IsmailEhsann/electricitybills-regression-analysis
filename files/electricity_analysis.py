#!/usr/bin/env python3
"""
Household Electricity Bills: An Econometric Analysis
====================================================

Python reproduction (and tidy-up) of the original R coursework script.

What this script does
---------------------
1. Loads the Stata file and audits data quality (missing values, duplicates, implausible ages)
2. Cleans the data (age restriction 18-100)
3. Produces descriptive statistics
4. Produces exploratory visualisations (distribution, box plot, scatter plots, correlations)
5. Estimates an OLS multiple regression of `bill` on household characteristics
6. Runs robustness checks: multicollinearity (VIF), heteroscedasticity (Breusch-Pagan),
   functional form (RESET), residual normality (Jarque-Bera), heteroscedasticity-robust
   (Huber-White / HC1) standard errors and an F-test on `meter`
7. Estimates a log-linear specification, motivated by the right-skew in `bill`
8. Saves every table (CSV / HTML / text) and figure (PNG) to an output folder

Usage
-----
    pip install pandas numpy scipy statsmodels matplotlib seaborn
    python electricity_analysis.py                      # expects electricity.dta next to script
    python electricity_analysis.py path/to/data.dta     # or pass a path
    python electricity_analysis.py data.dta -o results  # custom output folder
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.colors import LogNorm
from scipy import stats
from statsmodels.iolib.summary2 import summary_col
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

AGE_MIN, AGE_MAX = 18, 100

# Regressors used in the model (same specification as the R coursework)
REGRESSORS = [
    "meter",
    "adultslivinginhouse",
    "environmentalviews",
    "children",
    "heating",
    "pollutionindex",
    "housesize",
]
MODEL_FORMULA = "bill ~ " + " + ".join(REGRESSORS)
LOG_MODEL_FORMULA = "np.log(bill) ~ " + " + ".join(REGRESSORS)

# Human-readable labels for tables and charts
LABELS = {
    "bill": "Monthly electricity bill (£)",
    "meter": "Has electric meter (1 = yes)",
    "adultslivinginhouse": "Adults living in house",
    "environmentalviews": "Environmental views (1-5)",
    "children": "Number of children",
    "heating": "Electric heating (1 = yes)",
    "pollutionindex": "Pollution index",
    "housesize": "House size (m²)",
    "houseprice": "House price (£)",
    "householdsalary": "Household salary (£)",
    "age": "Age",
    "reception": "Reception rooms",
}

# Consistent visual style
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
PRIMARY, SECONDARY, ACCENT = "#3B4BA3", "#D9822B", "#2A9D8F"


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    path = out_dir / "figures" / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure -> {path}")


def save_table(df: pd.DataFrame, out_dir: Path, name: str, index: bool = True) -> None:
    """Write a DataFrame as both CSV and HTML."""
    df.to_csv(out_dir / "tables" / f"{name}.csv", index=index)
    df.to_html(out_dir / "tables" / f"{name}.html", index=index, border=0, classes="table")
    print(f"  saved table  -> {out_dir / 'tables' / name}.(csv|html)")


# --------------------------------------------------------------------------------------
# 1. Loading and cleaning
# --------------------------------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_stata(path)
    print(f"Loaded {path.name}: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def audit_data(df: pd.DataFrame) -> None:
    """Data-quality checks before any modelling."""
    section("DATA QUALITY AUDIT")
    print(f"Missing values (total): {int(df.isna().sum().sum())}")
    print(f"Duplicate household IDs: {int(df['hh_id'].duplicated().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")

    too_young = int((df["age"] < AGE_MIN).sum())
    too_old = int((df["age"] > AGE_MAX).sum())
    print(f"Ages below {AGE_MIN}: {too_young}  |  ages above {AGE_MAX}: {too_old} "
          f"(max recorded age = {df['age'].max()})")
    print(f"Non-positive bills (would break log transform): {int((df['bill'] <= 0).sum())}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Restrict the sample to respondents aged 18-100.

    NOTE: the original R script created `filtered_age` but then fitted the model on the
    unfiltered `electricity` data, so the restriction never took effect. Here the filtered
    sample is what the analysis actually uses. `age_filter_sensitivity` shows whether that
    choice matters.
    """
    section("DATA CLEANING")
    clean = df[df["age"].between(AGE_MIN, AGE_MAX)].copy()
    print(f"Age restriction [{AGE_MIN}, {AGE_MAX}] removed {len(df) - len(clean)} rows "
          f"({len(df)} -> {len(clean)})")
    return clean


# --------------------------------------------------------------------------------------
# 2. Descriptive statistics
# --------------------------------------------------------------------------------------

def descriptive_stats(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    section("DESCRIPTIVE STATISTICS")
    cols = ["bill"] + REGRESSORS
    desc = df[cols].agg(["count", "mean", "std", "min", lambda s: s.quantile(0.25),
                         "median", lambda s: s.quantile(0.75), "max", "skew"]).T
    desc.columns = ["N", "Mean", "St. Dev.", "Min", "25th pct", "Median", "75th pct", "Max", "Skewness"]
    desc.index = [LABELS[c] for c in desc.index]
    desc = desc.round(3)
    print(desc.to_string())
    save_table(desc, out_dir, "descriptive_statistics")
    return desc


# --------------------------------------------------------------------------------------
# 3. Visualisations
# --------------------------------------------------------------------------------------

def plot_bill_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    """Histogram of bill, raw vs log-transformed, with skewness annotated."""
    bill = df["bill"]
    log_bill = np.log(bill)
    skew_raw, skew_log = stats.skew(bill), stats.skew(log_bill)

    print(f"  Skewness of bill: {skew_raw:.3f}  ->  of log(bill): {skew_log:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, data, skew, title, xlabel in [
        (axes[0], bill, skew_raw, "Distribution of electricity bills", "Monthly bill (£)"),
        (axes[1], log_bill, skew_log, "Log-transformed distribution", "log(monthly bill)"),
    ]:
        sns.histplot(data, bins=30, color=PRIMARY, edgecolor="white", kde=True, ax=ax)
        ax.set(title=title, xlabel=xlabel, ylabel="Number of households")
        ax.text(0.97, 0.95, f"Skewness = {skew:.2f}", transform=ax.transAxes,
                ha="right", va="top", bbox=dict(boxstyle="round", fc="white", ec="lightgrey"))
    fig.suptitle("Electricity bills are strongly right-skewed; logging them fixes most of it",
                 fontsize=12, y=1.02)
    save_fig(fig, out_dir, "01_bill_distribution")


def plot_bill_by_meter(df: pd.DataFrame, out_dir: Path) -> None:
    order = [0, 1]
    tick_labels = ["No meter", "Has meter"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.boxplot(data=df, x="meter", y="bill", order=order, hue="meter", palette=[SECONDARY, PRIMARY],
                legend=False, width=0.5, fliersize=0, ax=ax)
    sns.stripplot(data=df, x="meter", y="bill", order=order, color="black", alpha=0.25, size=3, ax=ax)

    means = df.groupby("meter")["bill"].mean()
    ax.scatter([0, 1], [means[0], means[1]], marker="D", color="white", edgecolor="black",
               zorder=5, label="Mean")
    ax.set_xticks(order, tick_labels)
    ax.set(title="Electricity bill by presence of an electric meter", xlabel="", ylabel="Monthly bill (£)")
    ax.legend(loc="upper right")
    save_fig(fig, out_dir, "02_bill_by_meter")


def plot_bill_vs_housesize(df: pd.DataFrame, out_dir: Path) -> None:
    """Basic scatter with fitted line, then the same scatter coloured by salary and house price."""
    slope, intercept, r, *_ = stats.linregress(df["housesize"], df["bill"])
    print(f"  Bill vs house size: slope = £{slope:.3f} per m², R² = {r ** 2:.3f}")

    # (a) plain scatter + regression line
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.regplot(data=df, x="housesize", y="bill", scatter_kws=dict(color=PRIMARY, alpha=0.6, s=25),
                line_kws=dict(color=SECONDARY, lw=2), ax=ax)
    ax.set(title="Electricity bill against house size", xlabel=LABELS["housesize"],
           ylabel=LABELS["bill"])
    ax.text(0.03, 0.95, f"Slope: £{slope:.2f} per m²\nR² = {r ** 2:.2f}", transform=ax.transAxes,
            va="top", bbox=dict(boxstyle="round", fc="white", ec="lightgrey"))
    save_fig(fig, out_dir, "03a_bill_vs_housesize")

    # (b) and (c): colour by a third variable. Both are heavily skewed, so use a log colour scale.
    for col, suffix in [("householdsalary", "03b_bill_vs_housesize_by_salary"),
                        ("houseprice", "03c_bill_vs_housesize_by_houseprice")]:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        sc = ax.scatter(df["housesize"], df["bill"], c=df[col], cmap="viridis",
                        norm=LogNorm(df[col].min(), df[col].max()), s=35, alpha=0.85,
                        edgecolor="white", linewidth=0.3)
        xs = np.linspace(df["housesize"].min(), df["housesize"].max(), 100)
        ax.plot(xs, intercept + slope * xs, color="black", lw=1.8, ls="--", label="OLS fit")
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(f"{LABELS[col]} (log scale)")
        ax.set(title="Electricity bill against house size", xlabel=LABELS["housesize"],
               ylabel=LABELS["bill"])
        ax.legend(loc="upper left")
        ax.text(0.5, 1.01, f"Coloured by {LABELS[col].lower()}", transform=ax.transAxes,
                ha="center", fontsize=10, color="grey")
        save_fig(fig, out_dir, suffix)


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    cols = ["bill"] + REGRESSORS + ["houseprice", "householdsalary"]
    corr = df[cols].corr().rename(index=LABELS, columns=LABELS)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws=dict(shrink=0.8), ax=ax)
    ax.set_title("Correlation matrix")
    save_fig(fig, out_dir, "04_correlation_heatmap")


# --------------------------------------------------------------------------------------
# 4. Regression models
# --------------------------------------------------------------------------------------

def fit_models(df: pd.DataFrame):
    """Baseline OLS, OLS with HC1 robust SEs, and a log-linear model with HC1 robust SEs."""
    section("OLS REGRESSION")
    ols = smf.ols(MODEL_FORMULA, data=df).fit()
    print(ols.summary())

    ols_robust = smf.ols(MODEL_FORMULA, data=df).fit(cov_type="HC1")
    log_robust = smf.ols(LOG_MODEL_FORMULA, data=df).fit(cov_type="HC1")
    return ols, ols_robust, log_robust


def robustness_checks(ols, ols_robust, out_dir: Path) -> None:
    section("ROBUSTNESS CHECKS")

    # ---- 1. Multicollinearity (VIF) --------------------------------------------------
    print("\n1. Multicollinearity - Variance Inflation Factors (rule of thumb: > 5-10 is a concern)")
    X = ols.model.exog
    names = ols.model.exog_names
    vif = pd.DataFrame({
        "Variable": names,
        "VIF": [variance_inflation_factor(X, i) for i in range(X.shape[1])],
    })
    vif = vif[vif["Variable"] != "Intercept"].copy()
    vif["Variable"] = vif["Variable"].map(LABELS)
    vif["VIF"] = vif["VIF"].round(3)
    print(vif.to_string(index=False))
    save_table(vif, out_dir, "vif", index=False)

    # ---- 2. Heteroscedasticity (Breusch-Pagan) --------------------------------------
    print("\n2. Heteroscedasticity - Breusch-Pagan test (H0: constant error variance)")
    lm_stat, lm_p, f_stat, f_p = het_breuschpagan(ols.resid, ols.model.exog)
    bp = pd.DataFrame({
        "Statistic": [lm_stat],
        "Degrees of freedom": [len(REGRESSORS)],
        "P-value": [lm_p],
    })
    print(bp.to_string(index=False, float_format=lambda x: f"{x:.10g}"))
    verdict = "reject H0 -> heteroscedasticity present; use robust SEs" if lm_p < 0.05 \
        else "fail to reject H0 -> no evidence of heteroscedasticity"
    print(f"  => {verdict}")
    save_table(bp, out_dir, "breusch_pagan", index=False)

    # ---- 3. Functional form (RESET) & normality (Jarque-Bera) ------------------------
    print("\n3. Functional form - Ramsey RESET (H0: model correctly specified)")
    reset = linear_reset(ols, power=[2, 3], use_f=True)
    print(f"  F = {float(reset.statistic):.3f}, p = {float(reset.pvalue):.4g}")

    print("\n4. Residual normality - Jarque-Bera (H0: residuals are normal)")
    jb_stat, jb_p = stats.jarque_bera(ols.resid)
    print(f"  JB = {jb_stat:.3f}, p = {jb_p:.4g}")

    # ---- 4. Robust (Huber-White) standard errors ------------------------------------
    print("\n5. Coefficients with Huber-White (HC1) robust standard errors")
    robust_tbl = pd.DataFrame({
        "Coefficient": ols_robust.params,
        "Robust SE": ols_robust.bse,
        "t-stat": ols_robust.tvalues,
        "P-value": ols_robust.pvalues,
        "CI lower": ols_robust.conf_int()[0],
        "CI upper": ols_robust.conf_int()[1],
    }).round(4)
    robust_tbl.index = [LABELS.get(i, i) for i in robust_tbl.index]
    print(robust_tbl.to_string())
    save_table(robust_tbl, out_dir, "robust_coefficients")

    # ---- 5. F-test on meter -----------------------------------------------------------
    print("\n6. Hypothesis test: H0: meter coefficient = 0")
    f_classic = ols.f_test("meter = 0")
    f_robust = ols_robust.f_test("meter = 0")
    ftab = pd.DataFrame({
        "Test": ["Classical F-test", "Robust (HC1) Wald test"],
        "F-statistic": [float(f_classic.fvalue), float(f_robust.fvalue)],
        "P-value": [float(f_classic.pvalue), float(f_robust.pvalue)],
    }).round(4)
    print(ftab.to_string(index=False))
    save_table(ftab, out_dir, "f_test_meter", index=False)


def age_filter_sensitivity(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    """Does the age restriction change the story? Compare the key coefficients."""
    section("SENSITIVITY: ORIGINAL (UNFILTERED) VS AGE-RESTRICTED SAMPLE")
    full = smf.ols(MODEL_FORMULA, data=raw).fit(cov_type="HC1")
    restricted = smf.ols(MODEL_FORMULA, data=clean).fit(cov_type="HC1")
    cmp = pd.DataFrame({
        f"Unfiltered (n={int(full.nobs)})": full.params,
        f"Age {AGE_MIN}-{AGE_MAX} (n={int(restricted.nobs)})": restricted.params,
    }).round(4)
    cmp.index = [LABELS.get(i, i) for i in cmp.index]
    print(cmp.to_string())


def export_regression_table(ols, ols_robust, log_robust, out_dir: Path) -> None:
    """Stargazer-style side-by-side regression table."""
    section("REGRESSION TABLE")
    order = REGRESSORS + ["Intercept"]
    table = summary_col(
        [ols, ols_robust, log_robust],
        model_names=["(1) OLS", "(2) OLS, robust SE", "(3) log(bill), robust SE"],
        stars=True,
        float_format="%.3f",
        regressor_order=order,
        info_dict={"N": lambda m: f"{int(m.nobs)}"},
    )
    text = table.as_text()  # includes R-squared, adj. R-squared and the significance footnote
    print(text)
    (out_dir / "tables" / "regression_table.txt").write_text(text)
    (out_dir / "tables" / "regression_table.html").write_text(table.as_html())
    print(f"  saved table  -> {out_dir / 'tables' / 'regression_table'}.(txt|html)")


# --------------------------------------------------------------------------------------
# 5. Model diagnostics and results figures
# --------------------------------------------------------------------------------------

def plot_diagnostics(ols, df: pd.DataFrame, out_dir: Path) -> None:
    """Residual diagnostics for the linear vs the log-linear model."""
    log_model = smf.ols(LOG_MODEL_FORMULA, data=df).fit()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, (model, label) in enumerate([(ols, "Linear model: bill"),
                                          (log_model, "Log-linear model: log(bill)")]):
        fitted, resid = model.fittedvalues, model.resid
        std_resid = model.get_influence().resid_studentized_internal

        axes[row, 0].scatter(fitted, resid, s=18, alpha=0.6, color=PRIMARY)
        axes[row, 0].axhline(0, color=SECONDARY, lw=1.5)
        axes[row, 0].set(title=f"{label}\nResiduals vs fitted", xlabel="Fitted values", ylabel="Residuals")

        sm.qqplot(std_resid, line="45", ax=axes[row, 1], markerfacecolor=PRIMARY,
                  markeredgecolor=PRIMARY, alpha=0.6, markersize=4)
        axes[row, 1].set(title="Normal Q-Q (standardised residuals)")

        axes[row, 2].scatter(fitted, np.sqrt(np.abs(std_resid)), s=18, alpha=0.6, color=PRIMARY)
        axes[row, 2].set(title="Scale-location", xlabel="Fitted values", ylabel="√|standardised residual|")
    fig.tight_layout()
    save_fig(fig, out_dir, "05_residual_diagnostics")


def plot_coefficients(ols_robust, out_dir: Path) -> None:
    """Coefficient plot with 95% robust confidence intervals, excluding the intercept."""
    ci = ols_robust.conf_int().drop("Intercept")
    coefs = ols_robust.params.drop("Intercept")
    order = coefs.sort_values().index
    labels = [LABELS[v] for v in order]

    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(order))
    ax.errorbar(coefs[order], y, xerr=[coefs[order] - ci.loc[order, 0], ci.loc[order, 1] - coefs[order]],
                fmt="o", color=PRIMARY, ecolor=PRIMARY, capsize=4, lw=1.8)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_yticks(y, labels)
    ax.set(xlabel="Effect on monthly bill (£), with 95% CI (HC1 robust)",
           title="What drives electricity bills?")
    save_fig(fig, out_dir, "06_coefficient_plot")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?", default=Path(__file__).with_name("electricity.dta"),
                        type=Path, help="Path to electricity.dta (default: next to this script)")
    parser.add_argument("-o", "--output", default=Path("outputs"), type=Path,
                        help="Output folder for tables and figures (default: ./outputs)")
    args = parser.parse_args()

    out_dir: Path = args.output
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    # Load, audit, clean
    raw = load_data(args.data)
    audit_data(raw)
    df = clean_data(raw)

    # Descriptives
    descriptive_stats(df, out_dir)

    # Visualisations
    section("EXPLORATORY VISUALISATIONS")
    plot_bill_distribution(df, out_dir)
    plot_bill_by_meter(df, out_dir)
    plot_bill_vs_housesize(df, out_dir)
    plot_correlation_heatmap(df, out_dir)

    # Models and robustness
    ols, ols_robust, log_robust = fit_models(df)
    robustness_checks(ols, ols_robust, out_dir)
    age_filter_sensitivity(raw, df)
    export_regression_table(ols, ols_robust, log_robust, out_dir)

    # Diagnostics and results figures
    section("MODEL DIAGNOSTIC FIGURES")
    plot_diagnostics(ols, df, out_dir)
    plot_coefficients(ols_robust, out_dir)

    print(f"\nDone. All outputs are in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
