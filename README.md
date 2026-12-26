# Drivers of Household Electricity Bills: A Regression Analysis

Which household and property characteristics have the greatest influence on monthly electricity bills? This project answers that question with multiple linear regression in Python (pandas, statsmodels, seaborn), including model diagnostics and robustness checks.

![Effect of a one standard deviation increase in each variable on the monthly bill](outputs/coefficients.png)

## Question

**Main question:** what drives household electricity bills?

Sub-questions:

1. **Household composition:** how much do house size, adults and children add to the bill?
2. **Metering:** is having an electric meter associated with a lower bill, once other factors are held constant?
3. **Heating:** how much extra does electric heating cost?
4. **Attitudes and environment:** do environmental views or local pollution have any measurable effect?
5. **Methodology:** does a linear model fit well, or does a log specification describe bills better?

## Data

`electricity.dta` is a household-level dataset in Stata format, supplied for an econometrics coursework: 466 households and 20 variables.

| Variable | Description |
|---|---|
| `hh_id` | Household identifier |
| `adultslivinginhouse` | Number of adults living in the house |
| `environmentalviews` | 5 = strongly agree, 1 = strongly disagree |
| `supplier`, `sup1`-`sup4` | Electricity supplier (1-4) and its dummy variables |
| `age` | Age of the household respondent |
| `children` | Number of children in the household |
| `meter` | 1 if the house has an electric meter |
| `workingpatterns` | Working patterns of household adults (1 = not working/retired, 4 = full time) |
| `education` | Years of education of the main household respondent |
| `heating` | 1 if the house has electric heating |
| `reception` | Number of reception rooms |
| `pollutionindex` | Index of air pollution at the address |
| `houseprice` | Estimated house price |
| `housesize` | Floor size in square metres |
| `householdsalary` | Total salary of all household adults |
| **`bill`** | **Monthly electricity bill (£), the outcome** |

## Approach

The notebook `electricity_bills_regression_analysis.ipynb` follows these steps:

0. Setup
1. Load data
2. Data quality and cleaning
3. Exploratory data analysis (variable selection, descriptives, bill distribution, relationships, correlations)
4. Ordinary least squares (OLS) model
5. Diagnostics (multicollinearity, heteroscedasticity)
6. Model comparison (OLS, robust standard errors, log model)
7. Results and findings

## Thought process and key decisions

### Data cleaning

There are no missing values and no duplicate rows or household IDs. The age variable, however, goes as high as 169, which is clearly an error. I kept ages 18 to 100, which removed 18 rows (466 to 448). All later analysis uses the filtered data frame `df`, and the raw data stays untouched in `electricity`.

### Choosing the variables

I chose seven regressors because each has a plausible, direct link to electricity use or cost:

- **Property size:** `housesize`. Larger properties use more electricity.
- **Occupants:** `adultslivinginhouse` and `children`. More people mean more usage.
- **Heating and metering:** `heating` and `meter`. The type of heating and the billing arrangement can change what a household pays.
- **Attitudes and environment:** `environmentalviews` and `pollutionindex`. Behavioural and local factors that may influence usage.

I left out `houseprice`, `householdsalary` and `reception`. They are all related to the bill (correlations of 0.73, 0.64 and 0.51), but they also overlap with the variables already in the model: `householdsalary` correlates 0.91 with `housesize`, `reception` 0.62 and `houseprice` 0.57. I kept the model deliberately simple so the main drivers show clearly, and `housesize` already measures property size directly. `supplier` is left out because supplier price quotes can't be compared directly.

The trade-off is omitted variable bias. `houseprice` and `reception` are only moderately correlated with `housesize`, so they may carry independent information, and the `housesize` coefficient may partly pick up their effects.

### Exploring the bill

The bill is strongly right-skewed (skewness 2.06): the mean is £19.39 against a median of £13.36, and the maximum is £113.38. Most households pay low to moderate bills, with a long tail of high-bill households pulling the mean up.

OLS assumes residuals that are roughly symmetric with constant variance, and a heavily skewed outcome often breaks both. Taking logs brings the skewness down to 0.06. The centre of the log histogram is around 2.6, and `exp(2.6)` is about £13.46, close to the median. It is not a perfect bell: there are small bumps around 2 and 3.5, which may be noise, or may hint at subgroups of households (for example with and without electric heating) mixed together.

### Relationships with the bill

- **Meter:** 102 households have no meter and 346 do. The mean bill is £23.45 without one and £18.20 with one (a gap of about £5.26), but the medians are very close (£13.73 vs £13.30). The gap in means therefore comes from a long tail of very high bills among unmetered households (standard deviation 22.26 vs 16.29). One untested possibility is that unmetered households are less aware of what they spend; the data cannot show whether that is true.
- **Heating:** 90 households have no electric heating and 358 do. Means are £13.96 vs £20.76 and medians £7.82 vs £14.04, so the whole distribution shifts up, not just the tail.
- **House size:** a simple regression of the bill on house size gives a slope of £0.376 per m² (R² = 0.513, r = 0.72, 95% CI approximately £0.34 to £0.41). Each extra 10 m² is associated with a bill about £3.76 higher. The relationship is roughly linear, and the spread of bills widens for bigger houses. This slope probably overstates the effect of house size, because larger houses also tend to have more adults (r = 0.85).

### Correlations

Correlation with the bill: adults 0.77, house size 0.72, heating 0.15, children 0.08, environmental views 0.04, pollution index -0.10, meter -0.12. The strongest overlap between regressors is adults with house size (r = 0.85). The left-out variables are strongly related to the bill and overlap with the chosen regressors, most of all `householdsalary` (r = 0.91 with `housesize`).

### The OLS model

```
bill ~ meter + adultslivinginhouse + environmentalviews + children + heating + pollutionindex + housesize
```

The regressors explain about 65% of the variation in bills (R² = 0.657, adjusted R² = 0.652, N = 448). The adjusted value is almost identical, so the seven variables are not inflating the fit, and the F-test is highly significant (F = 120.4, p = 4.53e-98).

| Variable | Coefficient | Std. error | p-value |
|---|---|---|---|
| `adultslivinginhouse` | 9.396 | 0.818 | < 0.001 |
| `heating` | 7.375 | 1.252 | < 0.001 |
| `meter` | -4.540 | 1.200 | < 0.001 |
| `children` | 1.612 | 0.590 | 0.007 |
| `housesize` | 0.099 | 0.028 | < 0.001 |
| `pollutionindex` | -0.050 | 0.026 | 0.055 |
| `environmentalviews` | -0.494 | 0.596 | 0.407 |

Five of the seven regressors are significant at the 5% level, and their signs match expectations: more adults, children, space and heating mean a higher bill. The meter coefficient is negative, meaning metered households pay less, but this is an association and the data cannot say why. The intercept (-£6.40) has no real meaning, because no household has zero adults and zero size. The coefficients are in different units, so their sizes alone do not show which variable matters most.

### Diagnostics

- **Multicollinearity (VIF):** all below 3.7 (adults 3.66, house size 3.68, everything else about 1.0). There is no concern, even though adults and house size correlate at 0.85. A common threshold is 5 to 10. The condition number (459) in the OLS output is high only because the variables are on very different scales.
- **Heteroscedasticity (Breusch-Pagan):** the statistic is 53.49 (p = 2.97e-09), so constant error variance is rejected. The model's errors are not the same size for every household: small bills are predicted fairly accurately, large ones much less so. The residual plot shows the same fan shape. In practice, the standard errors and p-values from the basic model can't be fully trusted, so I use robust standard errors (HC1). The coefficients do not change, only their standard errors and p-values.
- **Residual normality:** the residuals are lopsided (Jarque-Bera p is effectively 0, skewness 2.04, kurtosis 12.5). With 448 households, tests on the coefficients are still reasonably reliable, but the model should not be used to give a precise range for any single household's bill. Durbin-Watson can be ignored, because it applies to data over time and this is a one-off cross-section.

### Robustness

| | OLS | OLS robust | Log model |
|---|---|---|---|
| `adultslivinginhouse` | 9.396*** | 9.396*** | 0.435*** |
| `heating` | 7.375*** | 7.375*** | 0.521*** |
| `meter` | -4.540*** | -4.540*** | -0.115** |
| `children` | 1.612*** | 1.612*** | 0.104*** |
| `housesize` | 0.099*** | 0.099*** | 0.006*** |
| `pollutionindex` | -0.050* | -0.050** | -0.001 |
| `environmentalviews` | -0.494 | -0.494 | -0.019 |
| R² | 0.657 | 0.657 | 0.691 |

\* p<0.1, \*\* p<0.05, \*\*\* p<0.01

- **Robust standard errors** recalculate the standard errors to allow for the unequal error size, and leave the coefficients unchanged. The standard errors move in both directions: larger for adults (0.818 to 1.102), smaller for heating (1.252 to 0.958). The stars are the same for every variable except `pollutionindex`, which goes from `*` to `**`, so the main findings hold.
- **Log model:** because bills are skewed, this version uses `log(bill)`. Its coefficients are in log units, so their sizes can't be compared with the OLS columns. All seven signs match the OLS model and the same variables are significant. `environmentalviews` is not significant in either model, and `pollutionindex` is not significant in the log model. The R² values (0.657 vs 0.691) can't be compared directly because the outcomes differ (bill vs log of bill). Overall, the two models tell the same story, so the log model works as a robustness check.

### Which variable matters most?

To compare variables measured in different units, I multiplied each coefficient by the standard deviation of its variable, which gives the change in the monthly bill for a typical-sized increase:

| Variable | Change in bill (£) |
|---|---|
| `adultslivinginhouse` | +10.99 |
| `housesize` | +3.37 |
| `heating` | +2.96 |
| `children` | +1.38 |
| `environmentalviews` | -0.42 |
| `pollutionindex` | -0.97 |
| `meter` | -1.91 |

The number of adults has by far the largest effect. For the binary variables (`meter`, `heating`) a one standard deviation change is less natural, so treat their rows as a rough guide. Adults and house size overlap (r = 0.85), so their separate contributions are harder to untangle than the table suggests.

## Findings

- **Adults and heating have the biggest effects.** Each extra adult is associated with about £9.40 more per month, and electric heating with about £7.38 more.
- **Metered households pay about £4.54 less**, holding the other variables constant.
- **Children and house size** have smaller but significant positive effects.
- **Environmental views** have no significant effect, and the **pollution index** effect changes with the model, so it is not a robust result.
- **Robustness:** robust standard errors and a log model lead to the same main conclusions.

## Limitations

- These are associations in observational data, not causal effects.
- The model leaves out property value (`houseprice`), which is strongly related to the bill, so the coefficients on the included variables, particularly `heating`, may partly reflect it.
- The residuals are skewed and have heavy tails, so the model explains relationships better than it predicts individual bills.
- `environmentalviews` is an ordinal 1-5 scale treated as a continuous number.
- The data is a single cross-section, so it says nothing about changes over time.

## Possible extensions

- Add `houseprice` to the model and check how much the other coefficients move.
- Draw the residual diagnostics for the log model, not just the linear one.
- Test a model that includes the supplier dummies.

## Reproducing the analysis

1. Clone the repository and place `electricity.dta` in the same folder as the notebook.
2. Install the dependencies:
   ```
   pip install pandas numpy scipy statsmodels matplotlib seaborn jupyter
   ```
3. Open `electricity_bills_regression_analysis.ipynb` and choose **Restart Kernel and Run All**. The tables and chart are saved to an `outputs/` folder.

## Repository structure

```
.
├── electricity_bills_regression_analysis.ipynb
├── electricity.dta
├── outputs/
│   ├── coefficients.png
│   ├── descriptive_statistics.html
│   └── model_comparison.html
└── README.md
```
