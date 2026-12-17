# Does electric car adoption reduce road-transport related NOx emissions?

## A zero-emission road trip in search of evidence

### By Alina Loacker, Amanda Loeb and Max Laurent

Under the supervision of Dr. Edoardo Chiarotti and Dr. Quentin Gallea

## Why you should join us on this road trip

Nitrogen oxides (NOx) rarely make the headlines, yet they harm our health. NOx refers collectively to nitric oxide (NO) and nitrogen dioxide (NO₂). Combustion processes release mostly NO, which is oxidised to NO₂ in the atmosphere, while some NO₂ is also emitted directly. NO₂ is the more harmful of the two and is thus the focus of air quality guidelines. In 2023, long-term exposure to NO₂ above the WHO guideline was linked to about 34,000 premature deaths in the EU-27 and 56,000 across 41 European countries (EEA, 2025; Soares et al., 2025). Road transport is an important source of NOx emissions (see Appendix 1) that policy can act on to decrease emissions close to where people live.

Promoting the adoption of electric vehicles (EVs) might be a tool to reduce emissions, as EVs have no tailpipe emissions. Moreover, the diffusion of electric cars seems to represent a textbook example of a positive tipping point: greater adoption lowers costs, expands charging infrastructure and increases consumer acceptance, thereby accelerating further adoption (Sharpe and Lenton, 2021). But does a larger EV fleet really translate into measurably lower NOx emissions?

The evidence is encouraging but not settled:

- **Simulations** project gains of very different sizes. A fleet electrification of about 40% cuts total NOx emissions by 11% in Barcelona and 17% in Madrid (Soret et al., 2014), and a study of Turin also finds lower NO₂ (Rizza et al., 2021). At EU level, national deployment plans will potentially lower urban NO₂ by at most about 6% until 2030 (Gómez Vilchez et al., 2019). Benefits also depend on how electricity is generated (Buekers et al., 2014).
- **Observed data** come mainly from the United States in our literature review. In California (2013–2019), the association between zero-emission vehicles and NO₂ was not statistically significant (Garcia et al., 2023). Across US monitoring sites (2018–2023), more EVs were associated with lower NOx concentrations (Lemay et al., 2025). In California (2019–2023), an increase of 200 zero-emission vehicles per ZIP-code area was associated with a 1.1% decrease in NO₂ (Eckel et al., 2026).

Two important gaps remain. First, the European evidence identified in our review relies mainly on simulations rather than on observed vehicle fleets. Second, the US studies measure ambient pollutant concentrations, which are influenced by weather conditions and emissions from other sources rather than by the car fleet itself.

With our study, we aim to fill this research gap by providing a data-based analysis using a panel of 25 European countries over 2016–2024. Our two main research questions are the following:

1. Does a higher share of electric cars in the national fleet lead to lower road-transport related NOx emissions per capita?
2. Does this association depend on the degree of urbanisation?


To find answers to these questions, we invite you to join us in our electric car and embark on a road trip in search of statistical evidence. Before we can start, we need to pack the necessary material for such an analysis. Most importantly, we need data.

## Before we can drive off: Collecting the data

For the road-transport related NOx emissions per capita we use a dataset by the European Environment Agency that we combine with a population dataset by the World Bank. The EEA category we use is passenger cars. To make our text easier to understand, we will refer to this variable as NOx emissions in the following. For the EV share, we use data from Eurostat, which also covers passenger cars only.

Of course, a case like this rarely has one explanatory variable. We examine other variables that could matter (overview in Appendix 2):

- **GDP per capita:** richer households can more easily buy new and electric cars. Pollution also tends to rise and then fall as countries grow richer (Grossman and Krueger, 1995).
- **Transport policy stringency:** stricter measures (Nachtigall et al., 2022) may both encourage EVs and cut emissions from other cars.
- **Urbanisation:** larger cities have higher NO₂ concentrations, although emissions per person tend to fall with city size (Lamsal et al., 2013). The same rise in EV share may therefore matter differently in urban and rural countries.

We further believe that the following factors influence one or both of our variables:

- **Geography:** in large countries, where people drive long distances, electric cars with a limited range may be a less attractive alternative (Kim et al., 2017).
- **Culture:** openness towards electric vehicles is influenced by cultural norms and preferences (Novotny et al., 2022).
- **Technological development:** improvements in batteries and charging options are expected to increase the number of people adopting an EV (IEA, 2026).
- **COVID-19 pandemic:** the shutdown of many parts of social and economic life affected air pollution (Grange et al., 2021).

Because they are difficult to observe, we will use a special trick to account for them – stay tuned! The directed acyclic graph in Figure 1 summarises all variables and their potential relationships.

![Figure 1: DAG of the causal assumptions](https://raw.githubusercontent.com/Mxlrt69/Data_Science_Project/refs/heads/main/Files/DAG.png)

**Figure 1.** Causal assumptions: variables and their relationships (Directed Acyclic Graph).


Our material is nearly packed. However, before we drive off, we need to transform some of our data to fit our task.

## Data transformations: two choices matter

- **Log of NOx:** because the variable is strongly right-skewed (skewness = 1.56, see Appendix 3), we chose to log-transform it to limit the influence of extreme values. It also allows us to model proportional changes across countries with different starting levels.
- **EV share in levels:** even though it is also strongly skewed and below 0.5% in 61% of observations, we decided not to log-transform it. Because many observations round to zero, a log-transformation would require adding an arbitrary constant. One extra percentage point of EV share thus corresponds to a change of roughly 100 × β % in NOx per inhabitant.

The final balanced panel has 225 observations (25 countries × 9 years), with no duplicates or missing values. It covers EU members and Norway, Europe's most electrified country. Slovakia is dropped for missing population data, Cyprus for a missing policy score, and Luxembourg because its NOx emissions are far above those of all other countries, for measurement reasons (see Appendix 4). Results including Luxembourg are reported in the robustness section.

Our data come with limitations. Emissions are inventory estimates, not tailpipe measurements, and are attributed to the country where fuel is sold. EV share describes the fleet, not new sales or kilometres driven. National averages hide local conditions.

The full cleaning code and preliminary analysis are in our notebook on GitHub: https://github.com/Mxlrt69/Data_Science_Project/blob/74427bf351498731d6c188f2d92ed6922fcd5a8c/full_notebook.ipynb. Now we are ready to get started!


```python
# SETUP: install missing packages, import all libraries used in the article, fix seeds, set display options
import sys, subprocess, importlib.util

REQUIRED = {"numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib",
            "scipy": "scipy", "statsmodels": "statsmodels",
            "sklearn": "scikit-learn", "plotly": "plotly", "nbformat": "nbformat"}
missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import platform, warnings

# Data and plots
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly
import plotly.express as px
import plotly.graph_objects as go
from IPython.display import display

# Statistics and regression
import scipy.stats as st
import statsmodels
import statsmodels.formula.api as smf
from statsmodels.iolib.summary2 import summary_col
from itertools import combinations
from IPython.display import display, HTML

# Double machine learning (Part 4)
import sklearn
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning

SEED = 0
np.random.seed(SEED)

# Lasso convergence warnings do not affect the results; hidden for readability
warnings.filterwarnings("ignore", category=ConvergenceWarning)

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
```


```python
# DATA: load the final dataset (26 countries, 2016-2024) and define the main sample
URL = "https://raw.githubusercontent.com/Mxlrt69/Data_Science_Project/refs/heads/main/Files/final_dataset.csv"
df_all = pd.read_csv(URL)

X = "EV share (%)"
Y = "Road transport emissions per capita (kg)"
Z = "Degree of urbanisation (%)"
EPS = "Transport EPS (/20)"
GDP = "GDP per capita ppp adjusted ($)"

# Main sample: Luxembourg excluded (see Appendix 4)
df = df_all[df_all["Country"] != "Luxembourg"].reset_index(drop=True)
df["ln Y"] = np.log(df[Y])

df
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Country</th>
      <th>ISO3</th>
      <th>Year</th>
      <th>EV share (%)</th>
      <th>Road transport emissions per capita (kg)</th>
      <th>Degree of urbanisation (%)</th>
      <th>Transport EPS (/20)</th>
      <th>GDP per capita ppp adjusted ($)</th>
      <th>ln Y</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Austria</td>
      <td>AUT</td>
      <td>2016</td>
      <td>0.19</td>
      <td>6.97</td>
      <td>67.72</td>
      <td>4.44</td>
      <td>61572.63</td>
      <td>1.941615</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Austria</td>
      <td>AUT</td>
      <td>2017</td>
      <td>0.30</td>
      <td>6.57</td>
      <td>67.91</td>
      <td>5.39</td>
      <td>62535.81</td>
      <td>1.882514</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Austria</td>
      <td>AUT</td>
      <td>2018</td>
      <td>0.42</td>
      <td>6.06</td>
      <td>68.10</td>
      <td>5.39</td>
      <td>63777.94</td>
      <td>1.801710</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Austria</td>
      <td>AUT</td>
      <td>2019</td>
      <td>0.59</td>
      <td>5.46</td>
      <td>68.32</td>
      <td>5.82</td>
      <td>64609.28</td>
      <td>1.697449</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Austria</td>
      <td>AUT</td>
      <td>2020</td>
      <td>0.87</td>
      <td>4.05</td>
      <td>68.54</td>
      <td>7.18</td>
      <td>60276.33</td>
      <td>1.398717</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>220</th>
      <td>Sweden</td>
      <td>SWE</td>
      <td>2020</td>
      <td>1.13</td>
      <td>2.10</td>
      <td>87.94</td>
      <td>10.51</td>
      <td>59458.28</td>
      <td>0.741937</td>
    </tr>
    <tr>
      <th>221</th>
      <td>Sweden</td>
      <td>SWE</td>
      <td>2021</td>
      <td>2.21</td>
      <td>1.95</td>
      <td>88.17</td>
      <td>10.65</td>
      <td>62190.85</td>
      <td>0.667829</td>
    </tr>
    <tr>
      <th>222</th>
      <td>Sweden</td>
      <td>SWE</td>
      <td>2022</td>
      <td>3.97</td>
      <td>1.84</td>
      <td>88.40</td>
      <td>10.73</td>
      <td>62544.50</td>
      <td>0.609766</td>
    </tr>
    <tr>
      <th>223</th>
      <td>Sweden</td>
      <td>SWE</td>
      <td>2023</td>
      <td>5.86</td>
      <td>1.76</td>
      <td>88.63</td>
      <td>10.51</td>
      <td>62122.51</td>
      <td>0.565314</td>
    </tr>
    <tr>
      <th>224</th>
      <td>Sweden</td>
      <td>SWE</td>
      <td>2024</td>
      <td>7.20</td>
      <td>1.70</td>
      <td>88.86</td>
      <td>10.62</td>
      <td>62558.41</td>
      <td>0.530628</td>
    </tr>
  </tbody>
</table>
<p>225 rows × 9 columns</p>
</div>



## Choosing the direction of our drive: Correlation analysis

To choose the initial direction for our exploration, we start by looking at what our data tells us. Examining both variables independently reveals that the log-transformed NOx decreases over time (Figure 2a) while EV shares increase, even though the latter remain close to zero in most countries (Figure 2b).

The scatter plot (Figure 3) illustrates the relationship between the two variables across all countries and years. It reveals a slightly negative trend, indicating that a higher EV share is associated with lower NOx emissions, in line with our initial hypothesis. At the same time, the R-squared of the relationship is 0.02: only 2% of the observed variation in NOx emissions is explained by the linear relationship with EV share. This is helpful, but not quite what we expected. It is not surprising, though: countries differ strongly in baseline emissions, so a comparison across countries mostly reflects other differences.

Interestingly, the correlation within individual countries is much stronger. Interestingly, the correlation within individual countries is much stronger. In 19 of the 25 countries, EV share alone explains more than 50% of the variation in NOx emissions, with a negative sign (see Appendix 5), while two countries, Croatia and Romania, show a positive correlation. This is a first hint that country-specific conditions have a big influence on the relationship between our two variables. It motivates our approach: we add controls and compare each country only with itself over time, using country fixed effects.



```python
# FIGURE 2a: distribution of ln(road NOx per capita) by year, main sample (plotly, as in the full notebook)
countries = sorted(df["Country"].unique())
palette = px.colors.qualitative.Dark24 + px.colors.qualitative.Bold
country_colors = {c: palette[i % len(palette)] for i, c in enumerate(countries)}
ylab = "ln of road transport NOx emissions per capita (kg)"

fig = px.box(df, x="Year", y="ln Y", labels={"Year": "Year", "ln Y": ylab},
             title="Road transport related NOx emissions per capita (log) across EU countries by year",
             points=False)
fig.update_traces(selector=dict(type="box"), showlegend=False,
                  fillcolor="rgba(100,100,100,0.20)", line_color="rgba(180,180,180,0.85)",
                  boxmean=True, hoveron="points", hoverinfo="skip")

for country in countries:
    cd = df[df["Country"] == country]
    fig.add_trace(go.Scatter(
        x=cd["Year"], y=cd["ln Y"], mode="markers", name=country,
        marker=dict(color=country_colors[country], size=8, opacity=0.8),
        text=cd["Country"], customdata=cd[Y],
        hovertemplate="<b>%{text}</b><br>Year: %{x}<br>ln Y: %{y:.2f}<br>%{customdata:.2f} kg<extra></extra>",
        showlegend=False))

stats = (df.groupby("Year")["ln Y"]
           .agg(Minimum="min", Q1=lambda s: s.quantile(0.25), Median="median",
                Mean="mean", Q3=lambda s: s.quantile(0.75), Maximum="max").reset_index())
yrange = df["ln Y"].max() - df["ln Y"].min()
stats["hover_y"] = stats["Maximum"] + 0.04 * yrange

fig.add_trace(go.Scatter(
    x=stats["Year"], y=stats["hover_y"], mode="markers",
    marker=dict(size=28, color="rgba(0,0,0,0)"),
    customdata=stats[["Minimum", "Q1", "Median", "Mean", "Q3", "Maximum"]].to_numpy(),
    hovertemplate=("<b>Year: %{x}</b><br><br>Maximum: %{customdata[5]:.2f}<br>Q3: %{customdata[4]:.2f}"
                   "<br>Mean: %{customdata[3]:.2f}<br>Median: %{customdata[2]:.2f}"
                   "<br>Q1: %{customdata[1]:.2f}<br>Minimum: %{customdata[0]:.2f}<extra></extra>"),
    showlegend=False))

fig.update_layout(xaxis=dict(title="Year", type="category"), yaxis=dict(title=ylab),
                  hovermode="closest", template="plotly_white")
fig.show()
```



**Figure 2a.** Road-transport NOx emissions per capita (natural log of kg per inhabitant) across the 25 countries of the main sample, 2016–2024. Each dot is one country in one year; the boxes show the quartiles, the solid line the median and the dashed line the mean. To avoid a heavy legend, hover over a dot with your mouse to see the country, the year and the value, and over the top of a year to see its summary statistics. *Source: EEA (emissions), World Bank (population).*


```python
# FIGURE 2b: EV share by country, 2016-2024 (animated map, as in the full notebook)
map_ev = px.choropleth(
    df_all, locations="ISO3", locationmode="ISO-3",
    color=X, animation_frame="Year", scope="europe",
    range_color=(0, df_all[X].max()),
    color_continuous_scale=px.colors.sequential.Plasma,
    hover_name="Country",
    labels={X: "EV Share"})
map_ev.update_layout(title={"text": "Evolution of EV Share (%) per Country (2016-2024)",
                            "y": 0.9, "x": 0.5, "xanchor": "center", "yanchor": "top"})
map_ev.show()
```



**Figure 2b.** Share of electric vehicles in the passenger-car fleet (%) by country, 2016–2024. Use the play button or the slider to move through the years, and hover over a country to see its name and value. The scale is the same for all years, so the colours can be compared over time. Luxembourg is shown on the map but excluded from the main regressions. *Source: EEA/European Commission car-fleet data.*


```python
# FIGURE 3: ln(road NOx per capita) vs EV share, all countries and years (main sample)
fig3 = px.scatter(
    df, x=X, y="ln Y", color="Country", hover_data=["Year"],
    trendline="ols", trendline_scope="overall", trendline_color_override="black",
    labels={X: "EV share of the car fleet (%)", "ln Y": "ln(road NOx per capita)"},
    title="Scatter plot of logarithmized road NOx per capita and EV-share in percentage")
fig3.update_layout(showlegend=False, template="plotly_white",
                   width=900, height=520, margin=dict(l=70, r=30, t=80, b=70))
fig3.show()

fit3 = px.get_trendline_results(fig3).iloc[0]["px_fit_results"]
print(f"Pooled line: slope = {fit3.params[1]:.4f} per pp | R-squared = {fit3.rsquared:.3f} | N = {int(fit3.nobs)}")
```



    Pooled line: slope = -0.0147 per pp | R-squared = 0.019 | N = 225


**Figure 3.** Natural log of road-transport NOx emissions per capita against the EV share of the car fleet (%), for the 25 countries of the main sample, 2016–2024 (225 country-year observations). Each dot is one country in one year, coloured by country; hover over a dot to identify it (to avoid a heavy legend). The black line is the pooled linear fit without controls or fixed effects. *Source: EEA, World Bank (population), EEA/European Commission car-fleet data.*

## Gaining traction: OLS regression

Now we switch to the next gear. To understand our initial findings better and to drive further on our road towards a potential causal link between EV share and NOx emissions, we run an Ordinary Least Squares (OLS) regression, which quantifies the conditional relationship between the two variables and allows us to include further explanatory variables.

Based on the causal assumptions presented above and the insights from the exploratory data analysis, we specify our OLS model as follows:

$$\ln(\mathrm{NOx}_{it}) = \alpha_i + \gamma_t + \beta\,\mathrm{EV}_{it} + \theta\,\mathrm{EPS}_{it} + \delta\,\mathrm{GDP}_{it} + \lambda\,\mathrm{Urb}_{it} + \varepsilon_{it}$$

### Model specifications

Apart from including the control variables, we also introduce country and year fixed effects. By doing this, we implicitly account for the factors mentioned above. Country fixed effects capture persistent country-specific characteristics such as geography and culture, while year fixed effects account for common temporal shocks and developments, such as the COVID-19 pandemic and technological progress. We build the model step by step (M1 to M5). Standard errors are clustered by country.

### Results

In our first model (M1) without controls, the EV share coefficient of −0.0147 is insignificant: we cannot reject the null hypothesis that it equals zero.

Including country fixed effects in M3 marks a big change, a bit like a pit stop in Formula 1, where engineers change small things within seconds with a huge effect. The R-squared jumps from 0.054 (M2, with two controls) to 0.909. This substantial increase in explanatory power highlights the importance of accounting for country-specific characteristics. As in M2, the coefficient of −0.0329 for EV share in M3 is statistically significant at the 1% level, providing strong statistical evidence for a negative conditional association.

The final model including all controls and fixed effects (M5 without interaction) presents a slightly lower but still significant coefficient (−0.0247). It corresponds to a 2.4% lower NOx per inhabitant for each additional percentage point of EV share (95% confidence interval: −3.7% to −1.2%), and explains 94% of the observed variation.

Overall, our regression analysis provides statistical evidence of a negative relationship between EV share and NOx emissions per capita, which persists after accounting for control variables as well as country and year fixed effects. However, while these findings support our initial hypothesis, a causal reading would require that, within a country, changes in EV share are unrelated to other changes that affect emissions. Fixed effects cannot guarantee this, so we need more insights before potentially claiming causality.



```python
# MODEL DATA AND HELPERS (as in the full notebook)
urb_mean = df[Z].mean()          # urbanisation is centred on the 25-country mean

def prep(d):
    d = d.copy()
    d["EV"] = d[X]
    d["NOx"] = d[Y]
    d["lnY"] = np.log(d[Y])
    d["Urbc"] = d[Z] - urb_mean
    d["EPSt"] = d[EPS]
    d["GDPk"] = d[GDP] / 1000     # GDP in thousand dollars
    return d.reset_index(drop=True)

base = prep(df)                  # main sample: 25 countries
lux = prep(df_all)               # comparison sample: 26 countries (with Luxembourg)

ctrls = "Urbc + EPSt + GDPk + C(Country) + C(Year)"

def fitcl(formula, d):
    """OLS with standard errors clustered by country."""
    g = pd.factorize(d["Country"])[0]
    return smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": g})

def effect(b, model):
    """Percentage change for ln Y models, coefficient itself for level models."""
    return 100 * (np.exp(b) - 1) if model == "ln Y" else b

print(f"Mean urbanisation used for centring: {urb_mean:.2f} ({base['Country'].nunique()} countries, N = {len(base)})")
```

    Mean urbanisation used for centring: 73.43 (25 countries, N = 225)



```python
# TABLE 1: ln Y models M1 to M5 (no interaction), clustered standard errors
specs_tab = {
    "M1": ("lnY ~ EV",                                         ("No",  "No",  "No",  "No")),
    "M2": ("lnY ~ EV + EPSt + GDPk",                           ("Yes", "No",  "No",  "No")),
    "M3": ("lnY ~ EV + EPSt + GDPk + C(Country)",              ("Yes", "Yes", "No",  "No")),
    "M4": ("lnY ~ EV + EPSt + GDPk + C(Country) + C(Year)",    ("Yes", "Yes", "Yes", "No")),
    "M5 no interaction": ("lnY ~ EV + " + ctrls,               ("Yes", "Yes", "Yes", "Yes"))}

fits_tab = {}
for name, (f, flags) in specs_tab.items():
    r = fitcl(f, base)
    r.controls, r.fe_country, r.fe_year, r.urb = flags
    fits_tab[name] = r

info = {"N": lambda r: f"{int(r.nobs)}",
        "Controls (EPS, GDP)": lambda r: r.controls,
        "Country FE": lambda r: r.fe_country,
        "Year FE": lambda r: r.fe_year,
        "Urbanisation": lambda r: r.urb}

sc = summary_col(list(fits_tab.values()), stars=True, model_names=list(fits_tab.keys()),
                 regressor_order=["EV", "EPSt", "GDPk", "Urbc"], drop_omitted=True,
                 info_dict=info, float_format="%.4f")

tab = sc.tables[0]
info_order = ["R-squared", "R-squared Adj.", "N", "Controls (EPS, GDP)", "Country FE", "Year FE", "Urbanisation"]
coef_part = tab.iloc[[i for i, lab in enumerate(tab.index) if lab not in info_order]]
labels = {"EV": "EV share (pp)", "EPSt": "Transport EPS (/20)",
          "GDPk": "GDP per capita (per $1,000)", "Urbc": "Urbanisation (centred)"}
table1 = pd.concat([coef_part, tab.loc[info_order]]).rename(index=labels)
display(table1)
print("Dependent variable: ln(road NOx per capita). Standard errors clustered by country in parentheses. "
      "* p<.1, ** p<.05, *** p<.01")

r5 = fits_tab["M5 no interaction"]
b, (lo, hi) = r5.params["EV"], r5.conf_int().loc["EV"]
print(f"M5 no interaction: {effect(b, 'ln Y'):.2f}% per pp of EV share "
      f"[95% CI {effect(lo, 'ln Y'):.2f}, {effect(hi, 'ln Y'):.2f}]")
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>M1</th>
      <th>M2</th>
      <th>M3</th>
      <th>M4</th>
      <th>M5 no interaction</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>EV share (pp)</th>
      <td>-0.0147</td>
      <td>-0.0309**</td>
      <td>-0.0329***</td>
      <td>-0.0290***</td>
      <td>-0.0247***</td>
    </tr>
    <tr>
      <th></th>
      <td>(0.0121)</td>
      <td>(0.0136)</td>
      <td>(0.0076)</td>
      <td>(0.0083)</td>
      <td>(0.0064)</td>
    </tr>
    <tr>
      <th>Transport EPS (/20)</th>
      <td></td>
      <td>0.0241</td>
      <td>-0.1503***</td>
      <td>-0.0834**</td>
      <td>-0.0670*</td>
    </tr>
    <tr>
      <th></th>
      <td></td>
      <td>(0.0356)</td>
      <td>(0.0219)</td>
      <td>(0.0346)</td>
      <td>(0.0361)</td>
    </tr>
    <tr>
      <th>GDP per capita (per $1,000)</th>
      <td></td>
      <td>0.0030</td>
      <td>0.0016</td>
      <td>0.0050</td>
      <td>0.0051</td>
    </tr>
    <tr>
      <th></th>
      <td></td>
      <td>(0.0040)</td>
      <td>(0.0035)</td>
      <td>(0.0052)</td>
      <td>(0.0047)</td>
    </tr>
    <tr>
      <th>Urbanisation (centred)</th>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td>-0.0821*</td>
    </tr>
    <tr>
      <th></th>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td>(0.0440)</td>
    </tr>
    <tr>
      <th>R-squared</th>
      <td>0.0185</td>
      <td>0.0540</td>
      <td>0.9085</td>
      <td>0.9291</td>
      <td>0.9379</td>
    </tr>
    <tr>
      <th>R-squared Adj.</th>
      <td>0.0141</td>
      <td>0.0411</td>
      <td>0.8960</td>
      <td>0.9159</td>
      <td>0.9260</td>
    </tr>
    <tr>
      <th>N</th>
      <td>225</td>
      <td>225</td>
      <td>225</td>
      <td>225</td>
      <td>225</td>
    </tr>
    <tr>
      <th>Controls (EPS, GDP)</th>
      <td>No</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>Country FE</th>
      <td>No</td>
      <td>No</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>Year FE</th>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>Urbanisation</th>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>Yes</td>
    </tr>
  </tbody>
</table>
</div>


    Dependent variable: ln(road NOx per capita). Standard errors clustered by country in parentheses. * p<.1, ** p<.05, *** p<.01
    M5 no interaction: -2.44% per pp of EV share [95% CI -3.65, -1.21]


**Table 1.** Association between EV share and road-transport NOx emissions per capita (ln), 25 countries, 2016–2024. Each column adds one layer: controls (M2), country fixed effects (M3), year fixed effects (M4) and urbanisation (M5). The coefficient on EV share is the change in ln emissions for one more percentage point of EV share: -0.0247 in M5 corresponds to about -2.4% per percentage point. R² of models with fixed effects includes the explanatory power of the dummies, so it is not comparable with M1 and M2. The model with the EV × urbanisation interaction is in Appendix 7.

## Checking the map: Robustness of our findings


To make sure that we are on the right road, we test the robustness of our main model including all controls and fixed effects (M5 without interaction).


As summarised in Table 2, the negative relationship between EV share and NOx emissions is robust to using alternative samples and functional forms: it holds when Luxembourg is included (−2.6%), when any single country is dropped (−2.2% to −4.4%) or any two countries (−2.0% to −6.5%), when 2020 and/or 2021 are excluded (about −2.4% to −2.5%) and in a model in kilograms. Without Norway, the estimate is even larger (−4.4%). However, applying a wild cluster bootstrap to account for the relatively small number of countries raises the p-value from below 0.001 to about 0.21, so the choice of inference method influences the result.


A timing test, which extends the model with leads and lags of EV share, tells us that future EV share is correlated with current NOx emissions (lead coefficient = −0.047, marginally significant). With both a lead and a lag the individual coefficients are no longer significant, but their sum stays negative and significant (−0.013), about half the size of the baseline coefficient. The test is therefore not passed cleanly: it hints at remaining endogeneity, such as unobserved country-specific time trends of both variables (see Appendix 6).


To summarise, the tests show that the direction and approximate size of the average association are robust, but its statistical significance is not. The size depends on Norway, which accounts for most high EV shares, so we should be very careful with interpreting the association as a causal relationship.


```python
# HELPER: wild cluster bootstrap (restricted, Rademacher weights; Cameron, Gelbach and Miller, 2008)
def wild_cluster_p(formula, d, term="EV", B=9999, seed=0):
    mod = smf.ols(formula, data=d)
    y, Xm, names = mod.endog, mod.exog, mod.exog_names
    k = names.index(term)
    g = pd.factorize(d["Country"])[0]
    G = g.max() + 1
    idx = [np.where(g == j)[0] for j in range(G)]
    n, p = Xm.shape
    XtXi = np.linalg.inv(Xm.T @ Xm)
    c = Xm @ XtXi[:, k]                                  # weights of the k-th coefficient
    corr = G / (G - 1) * (n - 1) / (n - p)               # same small-sample factor as statsmodels

    def tstats(Y):
        beta = XtXi @ (Xm.T @ Y)
        E = Y - Xm @ beta
        v = np.zeros(Y.shape[1])
        for ix in idx:
            v += (c[ix, None] * E[ix]).sum(axis=0) ** 2  # cluster scores
        return beta[k] / np.sqrt(corr * v)

    t0 = tstats(y[:, None])[0]
    Xr = np.delete(Xm, k, axis=1)                        # model imposing H0: coefficient = 0
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fitr, er = Xr @ br, y - Xr @ br
    rng = np.random.default_rng(seed)
    W = rng.choice([-1.0, 1.0], size=(G, B))             # one sign per country and draw
    ts = tstats(fitr[:, None] + er[:, None] * W[g])
    return t0, float(np.mean(np.abs(ts) >= abs(t0)))

# Check: the bootstrap code reproduces the statsmodels t-statistic
r_chk = fits_tab["M5 no interaction"]
t0_chk, p_chk = wild_cluster_p("lnY ~ EV + " + ctrls, base)
assert np.isclose(t0_chk, r_chk.tvalues["EV"])
print(f"t (statsmodels) = {r_chk.tvalues['EV']:.4f} | t (bootstrap code) = {t0_chk:.4f} | wild cluster bootstrap p = {p_chk:.4f}")
```

    t (statsmodels) = -3.8619 | t (bootstrap code) = -3.8619 | wild cluster bootstrap p = 0.2068



```python
# TABLE 2: robustness of the association between EV share and road NOx per capita
f_main  = "lnY ~ EV + " + ctrls          # M5 without interaction, ln Y
f_level = "NOx ~ EV + " + ctrls          # M5 without interaction, level-level

def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"

def eff(v, unit):
    return 100 * (np.exp(v) - 1) if unit == "%" else v

def reg_row(label, f, d, unit="%", wild=False):
    r = fitcl(f, d)
    b, (lo, hi) = r.params["EV"], r.conf_int().loc["EV"]
    if wild:
        _, p = wild_cluster_p(f, d)
        ci, inf = "–", "Wild cluster bootstrap"
    else:
        p, inf = r.pvalues["EV"], "Clustered SE"
        ci = f"[{eff(lo, unit):.2f}, {eff(hi, unit):.2f}]" if unit == "%" else f"[{lo:.3f}, {hi:.3f}]"
    e = f"{eff(b, unit):.2f} %" if unit == "%" else f"{b:.3f} kg"
    return {"Specification": label, "Countries": d["Country"].nunique(), "N": int(r.nobs),
            "Effect of +1 pp EV share": e, "95% CI": ci, "p-value": fmt_p(p), "Inference": inf}

def leave_out_row(k, label):
    res = []
    for drop in combinations(sorted(base["Country"].unique()), k):
        r = fitcl(f_main, base[~base["Country"].isin(drop)])
        res.append((r.params["EV"], r.pvalues["EV"]))
    b, p = np.array([x[0] for x in res]), np.array([x[1] for x in res])
    return {"Specification": label, "Countries": 25 - k, "N": "–",
            "Effect of +1 pp EV share": f"{eff(b.min(), '%'):.2f} to {eff(b.max(), '%'):.2f} %",
            "95% CI": "–", "p-value": "max " + fmt_p(p.max()),
            "Inference": f"Clustered SE ({len(res)} estimates)"}

def header(text):
    return {"Specification": f"<b>{text}</b>"}

rows = [
    reg_row("Main model: M5 without interaction (ln Y)", f_main, base),
    header("Alternative samples:"),
    reg_row("With Luxembourg", f_main, lux),
    reg_row("Without Norway", f_main, base[base["Country"] != "Norway"]),
    leave_out_row(1, "Leaving out one other country (range, for illustration)"),
    leave_out_row(2, "Leaving out two countries (range, for illustration)"),
    reg_row("Without 2020", f_main, base[base["Year"] != 2020]),
    reg_row("Without 2021", f_main, base[base["Year"] != 2021]),
    reg_row("Without 2020 and 2021", f_main, base[~base["Year"].isin([2020, 2021])]),
    header("Alternative functional form:"),
    reg_row("M5 without interaction, level-level (kg per pp)", f_level, base, unit="kg"),
    header("Alternative inference method:"),
    reg_row("M5 without interaction (ln Y)", f_main, base, wild=True),
    reg_row("M5 without interaction, level-level (kg per pp)", f_level, base, unit="kg", wild=True)]

table2 = pd.DataFrame(rows).fillna("")
for c in ["Countries", "N"]:
    table2[c] = table2[c].map(lambda v: f"{v:.0f}" if isinstance(v, (int, float)) else v)
display(HTML(table2.to_html(index=False, escape=False)))
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Specification</th>
      <th>Countries</th>
      <th>N</th>
      <th>Effect of +1 pp EV share</th>
      <th>95% CI</th>
      <th>p-value</th>
      <th>Inference</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Main model: M5 without interaction (ln Y)</td>
      <td>25</td>
      <td>225</td>
      <td>-2.44 %</td>
      <td>[-3.65, -1.21]</td>
      <td><0.001</td>
      <td>Clustered SE</td>
    </tr>
    <tr>
      <td><b>Alternative samples:</b></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <td>With Luxembourg</td>
      <td>26</td>
      <td>234</td>
      <td>-2.57 %</td>
      <td>[-4.32, -0.79]</td>
      <td>0.005</td>
      <td>Clustered SE</td>
    </tr>
    <tr>
      <td>Without Norway</td>
      <td>24</td>
      <td>216</td>
      <td>-4.37 %</td>
      <td>[-6.94, -1.73]</td>
      <td>0.001</td>
      <td>Clustered SE</td>
    </tr>
    <tr>
      <td>Leaving out one other country (range, for illustration)</td>
      <td>24</td>
      <td>–</td>
      <td>-4.37 to -2.20 %</td>
      <td>–</td>
      <td>max 0.001</td>
      <td>Clustered SE (25 estimates)</td>
    </tr>
    <tr>
      <td>Leaving out two countries (range, for illustration)</td>
      <td>23</td>
      <td>–</td>
      <td>-6.54 to -2.05 %</td>
      <td>–</td>
      <td>max 0.011</td>
      <td>Clustered SE (300 estimates)</td>
    </tr>
    <tr>
      <td>Without 2020</td>
      <td>25</td>
      <td>200</td>
      <td>-2.43 %</td>
      <td>[-3.68, -1.16]</td>
      <td><0.001</td>
      <td>Clustered SE</td>
    </tr>
    <tr>
      <td>Without 2021</td>
      <td>25</td>
      <td>200</td>
      <td>-2.46 %</td>
      <td>[-3.72, -1.19]</td>
      <td><0.001</td>
      <td>Clustered SE</td>
    </tr>
    <tr>
      <td>Without 2020 and 2021</td>
      <td>25</td>
      <td>175</td>
      <td>-2.47 %</td>
      <td>[-3.78, -1.14]</td>
      <td><0.001</td>
      <td>Clustered SE</td>
    </tr>
    <tr>
      <td><b>Alternative functional form:</b></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <td>M5 without interaction, level-level (kg per pp)</td>
      <td>25</td>
      <td>225</td>
      <td>-0.059 kg</td>
      <td>[-0.083, -0.035]</td>
      <td><0.001</td>
      <td>Clustered SE</td>
    </tr>
    <tr>
      <td><b>Alternative inference method:</b></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <td>M5 without interaction (ln Y)</td>
      <td>25</td>
      <td>225</td>
      <td>-2.44 %</td>
      <td>–</td>
      <td>0.207</td>
      <td>Wild cluster bootstrap</td>
    </tr>
    <tr>
      <td>M5 without interaction, level-level (kg per pp)</td>
      <td>25</td>
      <td>225</td>
      <td>-0.059 kg</td>
      <td>–</td>
      <td>0.072</td>
      <td>Wild cluster bootstrap</td>
    </tr>
  </tbody>
</table>


**Table 2.** Robustness of the association between EV share and road-transport NOx emissions per capita (M5 without interaction). The effect is the percentage change in emissions for one more percentage point of EV share (kg for the level-level model). "Leaving out one or two countries" reports the range of all 25 and all 300 estimates, which includes the case without Norway. The wild cluster bootstrap (9,999 draws) gives a p-value but no confidence interval.


```python
# FIGURE 4: Table 2 in graphical form (ln Y; effect of +1 pp EV share, %)
def lnY_effect(d):
    r = fitcl(f_main, d)
    b, (lo, hi) = r.params["EV"], r.conf_int().loc["EV"]
    return [100 * (np.exp(v) - 1) for v in (b, lo, hi)]

def range_k(k):
    effs = [100 * (np.exp(fitcl(f_main, base[~base["Country"].isin(drop)]).params["EV"]) - 1)
            for drop in combinations(sorted(base["Country"].unique()), k)]
    return min(effs), max(effs)

items = [
    ("Main model (25 countries)",            "ci",    lnY_effect(base)),
    ("With Luxembourg (26)",                 "ci",    lnY_effect(lux)),
    ("Without Norway (24)",                  "ci",    lnY_effect(base[base["Country"] != "Norway"])),
    ("Leaving out one country (25 fits)",    "range", range_k(1)),
    ("Leaving out two countries (300 fits)", "range", range_k(2)),
    ("Without 2020",                         "ci",    lnY_effect(base[base["Year"] != 2020])),
    ("Without 2021",                         "ci",    lnY_effect(base[base["Year"] != 2021])),
    ("Without 2020 and 2021",                "ci",    lnY_effect(base[~base["Year"].isin([2020, 2021])]))]

fig, ax = plt.subplots(figsize=(9, 5.5))
first_ci = first_rg = True
for i, (lab, kind, v) in enumerate(items):
    if kind == "ci":
        e, lo, hi = v
        ax.errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", color="C0", capsize=3,
                    label="Estimate and 95% CI (clustered SE)" if first_ci else None)
        first_ci = False
    else:
        ax.plot(v, [i, i], color="C1", lw=4, marker="|", ms=14, solid_capstyle="butt",
                label="Range of estimates (no CI)" if first_rg else None)
        first_rg = False

ax.set_yticks(range(len(items)))
ax.set_yticklabels([it[0] for it in items])
ax.invert_yaxis()
ax.axvline(0, color="red", ls="--", lw=1)
ax.grid(alpha=0.3)
ax.set_xlabel("Change in road NOx per capita for +1 pp EV share (%)")
ax.set_title("Robustness of the average effect (ln Y, M5 without interaction)")
handles, labs = ax.get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.tight_layout(rect=[0, 0.06, 1, 1])
plt.show()
```


    
![png](final_report_files/final_report_22_0.png)
    


**Table 2 (graphical form).** The same results as Table 2 in graphical form: the dots are estimates with 95% confidence intervals (clustered standard errors), and the orange bars show the range of estimates when one or two countries are left out. The effect is negative in every case, and larger without Norway. The level-level and wild-bootstrap rows of the table are not shown because they use a different unit or have no interval.

## Following the curves as they come: Double machine learning

Keeping the previous results in the trunk of our car, we are ready for another step on our drive to investigate potential causality. So far, our control variables entered the models linearly. Double machine learning (DML) relaxes this assumption by estimating the relationship flexibly.

As Figure 4 summarises, the association between EV share and NOx emissions keeps its negative sign with different learners (−2.7% with a linear benchmark, −1.3% with random forest and −1.2% with gradient boosting), but it is insignificant with Lasso (−0.2%). The flexible tree-based learners give estimates about half as large as our baseline, so the linear model may overestimate the strength of the association.

What DML does not enable us to do is to relax unconfoundedness. To learn more about this, we move on.


```python
# DML HELPERS (double machine learning, partially linear panel model; as in the full notebook)
NREP = 5   # number of random splits; increase to 10 for a smoother median (slower)

learners = {
    "Linear (benchmark)": LinearRegression(),
    "Lasso (squares + interactions)": make_pipeline(
        StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
        LassoCV(cv=5, max_iter=50000)),
    "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0, n_jobs=-1),
    "Gradient boosting": GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                                   subsample=0.8, random_state=0)}

def two_way(s, d):
    """Remove country and year effects (balanced panel)."""
    return s - s.groupby(d["Country"]).transform("mean") - s.groupby(d["Year"]).transform("mean") + s.mean()

def features(d):
    W = pd.DataFrame({"eps": d["EPSt"], "gdp": d["GDPk"], "urb": d["Urbc"], "year": d["Year"]})
    for c in ["eps", "gdp", "urb"]:
        W[c + "_cm"] = W[c].groupby(d["Country"]).transform("mean")   # country average of each control
    return W.values

def prepare(d, outcome):
    d = d.sort_values(["Country", "Year"]).reset_index(drop=True)
    y = two_way(d[outcome], d).values
    t = two_way(d["EV"], d).values
    return d, y, t, features(d), pd.factorize(d["Country"])[0]

def split_resid(W, y, t, cid, learner, nfolds, rng):
    """One cross-fitting split by country: residuals of the outcome (u) and of EV share (v)."""
    G, n = cid.max() + 1, len(y)
    fold = rng.permutation(np.arange(G) % nfolds)[cid]
    u, v = np.zeros(n), np.zeros(n)
    for k in range(nfolds):
        te, tr = fold == k, fold != k
        u[te] = y[te] - clone(learner).fit(W[tr], y[tr]).predict(W[te])
        v[te] = t[te] - clone(learner).fit(W[tr], t[tr]).predict(W[te])
    return u, v

def dml_plr(d, outcome, learner, nfolds=5, nrep=NREP, seed=0):
    d, y, t, W, cid = prepare(d, outcome)
    G = cid.max() + 1
    thetas, ses, r2y, r2t = [], [], [], []
    for r in range(nrep):
        u, v = split_resid(W, y, t, cid, learner, nfolds, np.random.default_rng(seed + r))
        th = (v @ u) / (v @ v)
        s = np.bincount(cid, weights=v * (u - th * v))                 # cluster scores
        se = np.sqrt(G / (G - 1) * (s @ s)) / (v @ v)
        thetas.append(th); ses.append(se)
        r2y.append(1 - (u @ u) / (y @ y)); r2t.append(1 - (v @ v) / (t @ t))
    thetas, ses = np.array(thetas), np.array(ses)
    th = np.median(thetas)                                             # median over splits
    se = np.sqrt(np.median(ses ** 2 + (thetas - th) ** 2))             # with split variability
    return dict(theta=th, se=se, p=2 * (1 - st.norm.cdf(abs(th / se))),
                R2_outcome=np.mean(r2y), R2_EV=np.mean(r2t))
```


```python
# FIGURE 4: DML estimates (ln Y, main sample, 25 countries), effect of +1 pp EV share
rows = []
for name, learner in learners.items():
    res = dml_plr(base, "lnY", learner)
    th, se = res["theta"], res["se"]
    rows.append({"Method": f"DML - {name}",
                 "Effect (%)": 100 * (np.exp(th) - 1),
                 "CI low": 100 * (np.exp(th - 1.96 * se) - 1),
                 "CI high": 100 * (np.exp(th + 1.96 * se) - 1),
                 "p-value": res["p"], "R2 of EV-share model": res["R2_EV"]})
dml_tab = pd.DataFrame(rows)
display(dml_tab.round(3))

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.errorbar(dml_tab["Effect (%)"], range(len(dml_tab)),
            xerr=[dml_tab["Effect (%)"] - dml_tab["CI low"], dml_tab["CI high"] - dml_tab["Effect (%)"]],
            fmt="o", color="C0", capsize=3)
ax.set_yticks(range(len(dml_tab)))
ax.set_yticklabels(dml_tab["Method"])
ax.invert_yaxis()
ax.axvline(0, color="red", ls="--", lw=1)
ax.grid(alpha=0.3)
ax.set_xlabel("Change in road NOx per capita for +1 pp EV share (%)")
ax.set_title("Average effect across DML models (ln Y; 95% CI, clustered s.e.)")
plt.tight_layout()
plt.show()
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Method</th>
      <th>Effect (%)</th>
      <th>CI low</th>
      <th>CI high</th>
      <th>p-value</th>
      <th>R2 of EV-share model</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>DML - Linear (benchmark)</td>
      <td>-2.666</td>
      <td>-4.039</td>
      <td>-1.274</td>
      <td>0.000</td>
      <td>-0.098</td>
    </tr>
    <tr>
      <th>1</th>
      <td>DML - Lasso (squares + interactions)</td>
      <td>-0.224</td>
      <td>-1.782</td>
      <td>1.358</td>
      <td>0.780</td>
      <td>-0.808</td>
    </tr>
    <tr>
      <th>2</th>
      <td>DML - Random forest</td>
      <td>-1.291</td>
      <td>-2.050</td>
      <td>-0.526</td>
      <td>0.001</td>
      <td>0.188</td>
    </tr>
    <tr>
      <th>3</th>
      <td>DML - Gradient boosting</td>
      <td>-1.193</td>
      <td>-1.883</td>
      <td>-0.497</td>
      <td>0.001</td>
      <td>-0.066</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](final_report_files/final_report_26_1.png)
    


**Figure 4.** Effect of one more percentage point of EV share on road-transport NOx per capita (ln Y, 25 countries) estimated by double machine learning, with 95% confidence intervals (standard errors clustered by country). The linear learner is the benchmark; the Lasso uses squared and interaction terms of the controls; the random forest and gradient boosting are not tuned. Estimates are the median over five random splits of the countries. The EV-share model fits poorly for most learners (R² below zero except for the random forest), so the controls predict EV adoption badly.

## Can we trust the road signs? Analysing sensitivity


To claim a causal effect, we would need to control for all variables that influence both EV share and NOx emissions. Because there are endless potential confounders, we can never be sure about this. What we can do is test how sensitive our model is to omitted confounders (Cinelli and Hazlett, 2020).


As shown in Table 3, an unobserved confounder would have to explain about 36% of the residual variance of both EV share and NOx emissions to bring the estimate exactly to zero. A confounder explaining about 26% of both would already be enough to make the estimate statistically insignificant at the 5% level. To judge whether such strengths are plausible, we use urbanisation as a benchmark, as it is our observed control with the highest explanatory power. Figure 5 shows that even a confounder three times as strong as urbanisation would not bring the coefficient to zero: it would reduce it from −2.4% to about −1.0%. These calculations use conventional standard errors, and unobserved factors such as fleet renewal could be stronger than our benchmarks. The sign is therefore robust to moderate confounding, but this does not show that confounding is absent.


```python
# SENSITIVITY TO UNOBSERVED CONFOUNDERS (Cinelli and Hazlett, 2020): helpers and Table 3 (ln Y)
ctrl_terms = ["Urbc", "EPSt", "GDPk", "C(Country)", "C(Year)"]
f_sens = "lnY ~ EV + " + ctrls
ols_sens = smf.ols(f_sens, data=base).fit()      # conventional OLS, as in the sensemakr formulas
cl_sens = fitcl(f_sens, base)                    # clustered, for comparison

def partial_r2(d, y, terms, base_rhs):
    full = smf.ols(f"{y} ~ {base_rhs} + " + " + ".join(terms), data=d).fit()
    red = smf.ols(f"{y} ~ {base_rhs}", data=d).fit()
    return (full.rsquared - red.rsquared) / (1 - red.rsquared)

def rv_from_f(x):
    return 0.0 if x <= 0 else 0.5 * (np.sqrt(x ** 4 + 4 * x ** 2) - x ** 2)

def rv_stats(res, term="EV", q=1.0, alpha=0.05):
    t, dof = res.tvalues[term], res.df_resid
    f = abs(t) / np.sqrt(dof)
    f_alpha = st.t.ppf(1 - alpha / 2, dof - 1) / np.sqrt(dof - 1)
    return dict(estimate=res.params[term], se=res.bse[term], t=t, dof=dof,
                R2_EV_NOx_X=t ** 2 / (t ** 2 + dof),
                RV_q1=rv_from_f(q * f), RV_q1_alpha=rv_from_f(q * f - f_alpha))

def bound_strengths(r2d, r2y, k):
    """Strength of a confounder k times as strong as an observed control (both axes)."""
    r2dz = k * r2d / (1 - r2d)
    r2zx = k * r2d ** 2 / ((1 - k * r2d) * (1 - r2d))
    r2yz = ((np.sqrt(k) + np.sqrt(r2zx)) / np.sqrt(1 - r2zx)) ** 2 * (r2y / (1 - r2y))
    return r2dz, min(r2yz, 1.0)

bench_vars = {"Transport EPS": "EPSt", "GDP per capita": "GDPk", "Urbanisation": "Urbc"}
bench = {}
for name, xj in bench_vars.items():
    rest = " + ".join(t for t in ctrl_terms if t != xj)
    bench[name] = (partial_r2(base, "EV", [xj], rest), partial_r2(base, "lnY", [xj], f"EV + {rest}"))

s = rv_stats(ols_sens)
table3 = pd.DataFrame([{
    "Model": "ln Y", "Estimate": s["estimate"],
    "SE (OLS)": s["se"], "t (OLS)": s["t"],
    "SE (clustered)": cl_sens.bse["EV"], "t (clustered)": cl_sens.tvalues["EV"],
    "Partial R2 of EV with outcome (%)": 100 * s["R2_EV_NOx_X"],
    "RV q=1 (%)": 100 * s["RV_q1"], "RV q=1, alpha=.05 (%)": 100 * s["RV_q1_alpha"]}])
display(table3.round(4))

print("Urbanisation benchmark, strength of the confounder (%): R2 with EV share | R2 with outcome")
for k in (1, 2, 3):
    x, y = bound_strengths(*bench["Urbanisation"], k)
    print(f"  {k}x: {100 * x:.2f} | {100 * y:.2f}")
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>Estimate</th>
      <th>SE (OLS)</th>
      <th>t (OLS)</th>
      <th>SE (clustered)</th>
      <th>t (clustered)</th>
      <th>Partial R2 of EV with outcome (%)</th>
      <th>RV q=1 (%)</th>
      <th>RV q=1, alpha=.05 (%)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ln Y</td>
      <td>-0.0247</td>
      <td>0.004</td>
      <td>-6.1005</td>
      <td>0.0064</td>
      <td>-3.8619</td>
      <td>16.5246</td>
      <td>35.6823</td>
      <td>25.8844</td>
    </tr>
  </tbody>
</table>
</div>


    Urbanisation benchmark, strength of the confounder (%): R2 with EV share | R2 with outcome
      1x: 4.55 | 15.64
      2x: 9.09 | 31.43
      3x: 13.64 | 47.36


**Table 3.** Sensitivity of the ln Y estimate to unobserved confounding (Cinelli and Hazlett, 2020), 25 countries. The estimate and its standard error are shown both with conventional (OLS) and country-clustered standard errors. The partial R² of EV share with the outcome is the share of the residual variance of NOx emissions explained by EV share, given the controls. The robustness values (RV) give the strength an unobserved confounder would need, measured as the share of residual variance it explains with both EV share and the outcome: RV q = 1 is the value that drives the coefficient exactly to zero, and RV q = 1, α = .05 is the value that makes it statistically insignificant at the 5% level.


```python
# FIGURE 5: sensitivity contour plot, ln Y model
est, se, dof = ols_sens.params["EV"], ols_sens.bse["EV"], ols_sens.df_resid
LX, LY = 0.40, 0.60
GX, GY = np.meshgrid(np.linspace(0, LX, 201), np.linspace(0, LY, 201))
adj = est - np.sign(est) * se * np.sqrt(dof) * np.sqrt(GY * GX / (1 - GX))   # adjusted estimate

fig, ax = plt.subplots(figsize=(9, 6.5))
cs = ax.contour(GX * 100, GY * 100, adj, levels=12, colors="grey", linewidths=0.7)
ax.clabel(cs, fmt="%.3f", fontsize=7)
ax.contour(GX * 100, GY * 100, adj, levels=[0], colors="magenta", linestyles="--", linewidths=2)
ax.plot(0, 0, "^", color="black", ms=9, label="Estimate obtained")
ax.plot([], [], color="magenta", ls="--", lw=2, label="Adjusted estimate = 0")
first = True
for name, (r2d, r2y) in bench.items():
    for k in (1, 2, 3):
        x, y = bound_strengths(r2d, r2y, k)
        ax.plot(x * 100, y * 100, "D", color="red", ms=5,
                label="Benchmark (1x, 2x, 3x observed control)" if first else None)
        first = False
        ax.annotate(f"{k}x {name}", (x * 100, y * 100), fontsize=7, xytext=(4, 3), textcoords="offset points")

ax.set_xlim(0, LX * 100); ax.set_ylim(0, LY * 100)
ax.set_xlabel("Confounder partial R2 with EV share (%)")
ax.set_ylabel("Confounder partial R2 with outcome (%)")
ax.set_title("Adjusted estimate - ln Y model (confounder pushing the estimate towards zero)")
handles, labs = ax.get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=[0, 0.06, 1, 1])
plt.show()
```


    
![png](final_report_files/final_report_31_0.png)
    


**Figure 5.** Sensitivity of the ln Y estimate to unobserved confounding (Cinelli and Hazlett, 2020). The grey contours show the adjusted EV-share coefficient as a confounder gains strength, measured by its partial R² with EV share (x-axis) and with the outcome (y-axis). The magenta dashed curve marks where the adjusted estimate reaches zero. The black triangle is the observed estimate; the red diamonds are benchmarks for a confounder one, two or three times as strong as an observed control (transport EPS, GDP per capita, urbanisation), on both axes. Even a confounder three times as strong as urbanisation would only bring the estimate to -0.95% per percentage point, well short of zero.

## One last ascent before arriving: Analysing heterogeneity


On the last miles of our road trip, we look into heterogeneity. The relationship between EV share and NOx emissions might not be uniform across all contexts: as mentioned above, it could be moderated by urbanisation. Interestingly, our analysis provides insufficient evidence to support this hypothesis. The negative interaction coefficient of −0.0008 in the interaction model (see Appendix 7) suggests that the negative association becomes stronger as urbanisation increases, but it is not statistically significant (Figure 6). With clustered standard errors, the association is significant at the 90th percentile of urbanisation (−2.7%) but not at the median (−1.5%) or the 10th percentile (−0.3%), and without Norway the three values are almost identical. We therefore find insufficient evidence that urbanisation moderates the relationship between EV share and NOx emissions per capita. However, this does not allow us to rule out such heterogeneity.


```python
# HETEROGENEITY: does the EV-share association vary with urbanisation? (Figure 6)
het_res = fitcl("lnY ~ EV * Urbc + EPSt + GDPk + C(Country) + C(Year)", base)

b, V = het_res.params, het_res.cov_params()
print("Interaction term EV:Urbc =", round(b["EV:Urbc"], 5),
      "| p =", round(het_res.pvalues["EV:Urbc"], 4))

z = np.linspace(base["Urbc"].min(), base["Urbc"].max(), 100)
me = b["EV"] + b["EV:Urbc"] * z
var = (V.loc["EV", "EV"] + z**2 * V.loc["EV:Urbc", "EV:Urbc"]
       + 2 * z * V.loc["EV", "EV:Urbc"])
se = np.sqrt(var)
lo, hi = me - 1.96 * se, me + 1.96 * se

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(z, 100 * me, color="C0", lw=2, label="Marginal effect of +1 pp EV share")
ax.fill_between(z, 100 * lo, 100 * hi, color="C0", alpha=0.18, label="95% CI (clustered)")
ax.axhline(0, color="grey", lw=0.8, ls="--")
ax.axvline(base["Urbc"].mean(), color="grey", lw=0.8, ls=":")
ax.set_xlabel("Degree of urbanisation (%)")
ax.set_ylabel("Effect on ln NOx per capita (%)")
ax.set_title("Effect of EV share across urbanisation levels - ln Y model")
ax.legend(frameon=False, fontsize=9, loc="best")
fig.tight_layout()
plt.show()
```

    Interaction term EV:Urbc = -0.00076 | p = 0.4782



    
![png](final_report_files/final_report_34_1.png)
    


**Figure 6.** Heterogeneity of the EV-share effect by degree of urbanisation (ln Y, 25 countries). The line is the marginal effect of a one percentage point higher EV share on ln NOx per capita, from a model that interacts EV share with urbanisation and keeps the other controls and country and year fixed effects; the shaded band is the 95% confidence interval with standard errors clustered by country. Urbanisation is centred on its sample mean, so the horizontal axis runs from about -21% to +22% relative to the average country. The interaction term is small and not significant (p = 0.48), so the slope does not differ significantly across urbanisation levels.

## After the road trip is before the next one: Looking back

As we reach the end of our road trip to assess a potential causal relationship between EV share and NOx emissions, we lower the windows and look back.

### Key findings

A higher EV share is associated with lower NOx emissions per capita within European countries. The coefficient for EV share remained consistently negative across model specifications and was significant once controls and fixed effects were added. The robustness tests helped us stay grounded: the sign survived every check on the main model, but the size depends on Norway, and the wild cluster bootstrap and the timing test weaken the evidence. Double machine learning, which relaxes the functional form of the controls, gave smaller estimates. Our sensitivity analysis showed that, although we cannot claim that our model is unbiased, a confounder would need to be strong to bring the coefficient to zero. Finally, we do not find significant evidence that urbanisation moderates the relationship.

All along our trip we found negative associations between our two variables; only a few imprecise estimates in the DML and heterogeneity analyses turned positive. Nevertheless, we did not find sufficient proof for the size of the association or its significance to frame it as causal. But this does not mean that there is no effect: our sample may be too small or misspecified.

### Remaining limitations

- **Did we use the right data?** Our panel is rather small, covering only nine years, and countries were chosen based on data availability, which might bias the analysis. Vans, buses and trucks are excluded, and the definition of "urban" differs between countries.
- **Are we too early?** In 75.6% of our observations the EV share is below 1%, and only two countries exceed 10%. We do not observe much variation in most countries, and effects might still be too small to detect.
- **Is there something else?** Our analysis is not immune to omitted variables. The literature suggests fuel prices (Münzel et al., 2019), fleet renewal and diesel share (Anenberg et al., 2017).
- **Can we extrapolate?** Our dataset consists exclusively of European countries, so findings should be interpreted with great caution when applied elsewhere.

### The next road trip: Future directions

Our journey may have ended early in the story. As electric mobility approaches a potential tipping point, greater EV adoption and more observations could reveal effects that remain difficult to detect today. Including fuel prices, fleet composition, other vehicle types and local emissions data could improve our analysis, while exploiting differences in policy timing could strengthen causal identification.

Ultimately, the question is not only how quickly electric cars will spread, but whether they will replace the most polluting vehicles fast enough to improve the air we breathe.


## References


Anenberg, S. C., et al. (2017). Impacts and mitigation of excess diesel-related NOx emissions in 11 major vehicle markets. *Nature*, 545, 467–471.


Buekers, J., Van Holderbeke, M., Bierkens, J., & Int Panis, L. (2014). Health and environmental benefits related to electric vehicle introduction in EU countries. *Transportation Research Part D*, 33, 26–38. [https://doi.org/10.1016/j.trd.2014.09.002](https://doi.org/10.1016/j.trd.2014.09.002)


Cinelli, C., & Hazlett, C. (2020). Making sense of sensitivity: Extending omitted variable bias. *Journal of the Royal Statistical Society: Series B*, 82(1), 39–67.


Eckel, S. P., et al. (2026). Zero-emissions vehicle adoption and satellite-measured NO₂ air pollution in California, USA, from 2019 to 2023. *The Lancet Planetary Health*, 10(1), 101379. [https://doi.org/10.1016/j.lanplh.2025.101379](https://doi.org/10.1016/j.lanplh.2025.101379)


European Environment Agency (2025). *Harm to human health from air pollution in Europe: Burden of disease status, 2025*. [https://doi.org/10.2800/8961999](https://doi.org/10.2800/8961999)


Garcia, E., et al. (2023). California's early transition to electric vehicles: Observed health and air quality co-benefits. *Science of the Total Environment*, 867, 161761. [https://doi.org/10.1016/j.scitotenv.2023.161761](https://doi.org/10.1016/j.scitotenv.2023.161761)


Gómez Vilchez, J. J., et al. (2019). Modelling the impacts of EU countries' electric car deployment plans on atmospheric emissions and concentrations. *European Transport Research Review*, 11, 40. [https://doi.org/10.1186/s12544-019-0377-1](https://doi.org/10.1186/s12544-019-0377-1)


Grange, S. K., Lee, J. D., Drysdale, W. S., Lewis, A. C., Hueglin, C., Emmenegger, L., & Carslaw, D. C. (2021). COVID-19 lockdowns highlight a risk of increasing ozone pollution in European urban areas. *Atmospheric Chemistry and Physics*, 21(5), 4169–4185. [https://doi.org/10.5194/acp-21-4169-2021](https://doi.org/10.5194/acp-21-4169-2021)


Grossman, G. M., & Krueger, A. B. (1995). Economic growth and the environment. *The Quarterly Journal of Economics*, 110(2), 353–377. [https://doi.org/10.2307/2118443](https://doi.org/10.2307/2118443)


International Energy Agency (2026). *Global EV Outlook 2026*. IEA, Paris. [https://www.iea.org/reports/global-ev-outlook-2026](https://www.iea.org/reports/global-ev-outlook-2026)


Kim, S., Lee, J., & Lee, C. (2017). Does driving range of electric vehicles influence electric vehicle adoption? *Sustainability*, 9(10), 1783. [https://doi.org/10.3390/su9101783](https://doi.org/10.3390/su9101783)


Lamsal, L. N., Martin, R. V., Parrish, D. D., & Krotkov, N. A. (2013). Scaling relationship for NO₂ pollution and urban population size: A satellite perspective. *Environmental Science & Technology*, 47(14), 7855–7861. [https://doi.org/10.1021/es400744g](https://doi.org/10.1021/es400744g)


Lemay, A. C., Plata, D. L., & Zondlo, M. A. (2025). Observational evidence of the impact of electric vehicles on local air quality in the United States. *Environmental Science: Processes & Impacts*, 27, 3820–3831. [https://doi.org/10.1039/D5EM00559K](https://doi.org/10.1039/D5EM00559K)


Münzel, C., Plötz, P., Sprei, F., & Gnann, T. (2019). How large is the effect of financial incentives on electric vehicle sales? A global review and European analysis. *Energy Economics*, 84, 104493. [https://doi.org/10.1016/j.eneco.2019.104493](https://doi.org/10.1016/j.eneco.2019.104493)


Nachtigall, D., et al. (2022). The climate actions and policies measurement framework. *OECD Environment Working Papers*, No. 203. [https://doi.org/10.1787/2caa60ce-en](https://doi.org/10.1787/2caa60ce-en)


Novotny, A., Szeberin, I., Kovács, S., & Máté, D. (2022). National culture and the market development of battery electric vehicles in 21 countries. *Energies*, 15(4), 1539. [https://doi.org/10.3390/en15041539](https://doi.org/10.3390/en15041539)


Rizza, V., et al. (2021). Effects of deployment of electric vehicles on air quality in the urban area of Turin, Italy. *Journal of Environmental Management*, 297, 113416. [https://doi.org/10.1016/j.jenvman.2021.113416](https://doi.org/10.1016/j.jenvman.2021.113416)


Sharpe, S., & Lenton, T. M. (2021). Upward-scaling tipping cascades to meet climate goals: Plausible grounds for hope. *Climate Policy*, 21(4), 421–433. [https://doi.org/10.1080/14693062.2020.1870097](https://doi.org/10.1080/14693062.2020.1870097)


Soares, J., et al. (2025). *Assessing the environmental burden of disease related to air pollution in Europe in 2023*. Eionet Report ETC HE 2025/8. [https://doi.org/10.5281/zenodo.17658760](https://doi.org/10.5281/zenodo.17658760)


Soret, A., Guevara, M., & Baldasano, J. M. (2014). The potential impacts of electric vehicles on air quality in the urban areas of Barcelona and Madrid, Spain. *Atmospheric Environment*, 99, 51–63. [https://doi.org/10.1016/j.atmosenv.2014.09.048](https://doi.org/10.1016/j.atmosenv.2014.09.048)


*Data sources:* Eurostat (passenger cars by type of motor energy); European Environment Agency (road-transport NOx emissions); OECD (Environmental Policy Stringency / CAPMF; Economic Surveys: Luxembourg 2025); World Bank (GDP per capita, urbanisation, population).

**Reproducibility and AI use.** All tables and figures are generated by this notebook from the analysis-ready dataset in our repository; raw-data cleaning is documented in a separate notebook. AI tools were used for coding support, structuring and language revision; the authors checked the sources, the code and all reported results.

# Appendices

## Appendix 1: Share of road-transport related NOx emissions compared to overall NOx emissions


```python
# APPENDIX 1: share of road-transport NOx in total NOx emissions, cumulative 2016-2024

APP1_URL = ("https://raw.githubusercontent.com/Mxlrt69/Data_Science_Project/refs/heads/main/Files/appendix1_road_share.csv")
app1 = pd.read_csv(APP1_URL).sort_values("totalnoxkt", ascending=False).reset_index(drop=True)

# colours: one shade per country, total in a lighter tone, road transport in a darker one
totalcolors = px.colors.sample_colorscale(
    [[0.00, "#8B1A1A"], [0.35, "#C83C23"], [0.65, "#F28E2B"], [1.00, "#F8D878"]],
    len(app1))
roadcolors = px.colors.sample_colorscale(
    [[0.00, "#4E0A0A"], [0.35, "#8F1E14"], [0.65, "#C65B11"], [1.00, "#C9A52A"]],
    len(app1))

customdata = app1[["country", "totalnoxkt", "roadnoxkt", "roadsharepct"]].to_numpy()
hover = ("<b>%{customdata[0]}</b><br>"
         "Total NOx: %{customdata[1]:,.1f} kt<br>"
         "Road transport: %{customdata[2]:,.1f} kt<br>"
         "Road share: %{customdata[3]:.1f}%<extra></extra>")

fig = go.Figure()
fig.add_trace(go.Bar(
    x=app1["country"], y=app1["totalnoxkt"], width=0.78,
    marker=dict(color=totalcolors, line=dict(color="rgba(77,56,45,0.55)", width=0.7)),
    customdata=customdata, hovertemplate=hover, showlegend=False))
fig.add_trace(go.Bar(
    x=app1["country"], y=app1["roadnoxkt"], width=0.48,
    marker=dict(color=roadcolors, line=dict(color="rgba(77,56,45,0.65)", width=0.7)),
    customdata=customdata, hovertemplate=hover, showlegend=False))

fig.update_layout(
    template="plotly_white", barmode="overlay", bargap=0.12, showlegend=False,
    title=dict(text="Cumulative NOx emissions in EU countries, 2016-2024<br>"
                    "<sup>Total (outer bar) and road transport (inner bar)</sup>",
               x=0.04, xanchor="left", font=dict(size=22, color="#2F4565")),
    xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
    yaxis=dict(title="Cumulative NOx emissions (kt)",
               gridcolor="rgba(210,218,230,0.70)", zeroline=False),
    margin=dict(l=95, r=45, t=110, b=55), height=650)
fig.show()
```



**Appendix 1.** Cumulative road-transport NOx emissions compared with total NOx emissions, summed over 2016–2024 for each of the 26 European countries in the EEA data, ordered from the largest to the smallest total emitter. The wide, lighter bar is total NOx; the narrow, darker bar is the road-transport part of it. Road transport accounts for roughly 5% to 30% of total NOx depending on the country, and about one fifth for the five largest emitters; the rest comes from other sources. Hover over any bar to read the country's total emissions, its road-transport emissions and the resulting road-transport share in percent.

## Appendix 2: The variables used in the analysis, with their definitions, units and sources


| Variable | Definition | Unit | Source |
|---|---|---|---|
| Road-transport NOx (dependent variable, Y) | Nitrogen oxides (NO and NO₂) emitted by road transport (passenger cars), per inhabitant | kg per inhabitant (log in the model) | EEA; World Bank for population |
| EV share (independent variable, X) | Electric cars as a share of all passenger cars in the national fleet | Percentage points | Eurostat |
| Urbanisation (heterogeneity variable and control variable) | Population living in urban areas, as each country defines them | % of population | World Bank |
| GDP per capita (control variable) | Economic output per inhabitant at purchasing power parity | Constant 2021 international $ | World Bank |
| Transport policy stringency (control variable) | Market-based plus non-market-based transport policy scores, previous year | Score, rescaled 0-20 | OECD (CAPMF) |

*Note:* The panel is balanced over 25 countries and 2016-2024 (225 observations). The outcome enters the main models in logs, and transport policy stringency is lagged one year.

**Appendix 2.** The variables used in the analysis, with their definitions, units and sources. The outcome (Y) is road-transport NOx per capita and the explanatory variable (X) is the electric-car share of the passenger-car fleet; both come from official European sources and cover 25 countries over 2016-2024. Urbanisation serves both as the heterogeneity variable in the interaction model and as a control. GDP per capita and transport policy stringency enter as controls, the latter lagged one year so that policy is measured before the emissions it may affect. The outcome enters the main models in logs (see Appendix 3), and EV share enters linearly in percentage points.

## Appendix 3: Skewness analysis of the NOx emissions


```python
# APPENDIX 3: skewness of road-transport NOx, before and after the log transformation
y = df[Y]                       # road-transport NOx per capita (kg), 25 countries
ln_y = np.log(y)
vars_plot = {"Y (kg per capita)": y, "ln Y": ln_y}

# printed check: skewness, excess kurtosis and normality tests
print(f"{'variable':18s}{'skew':>8s}{'exc.kurt':>10s}{'skew p':>9s}{'JB p':>9s}")
for name, v in vars_plot.items():
    print(f"{name:18s}{stats.skew(v):8.2f}{stats.kurtosis(v):10.2f}"
          f"{stats.skewtest(v).pvalue:9.3f}{stats.jarque_bera(v).pvalue:9.3f}")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for j, (name, v) in enumerate(vars_plot.items()):
    sns.histplot(v, kde=True, ax=axes[0, j], color="C0")
    axes[0, j].set_title(f"{name}  (skewness {stats.skew(v):.2f})")
    axes[0, j].set_xlabel("")
    stats.probplot(v, dist="norm", plot=axes[1, j])
    axes[1, j].set_title("Normal Q-Q plot")
plt.suptitle("Road NOx per capita before and after the log transformation (25 countries)", y=1.01)
plt.tight_layout()
plt.show()
```

    variable              skew  exc.kurt   skew p     JB p
    Y (kg per capita)     1.56      4.84    0.000    0.000
    ln Y                 -0.07      0.58    0.678    0.189



    
![png](final_report_files/final_report_45_1.png)
    


**Appendix 3.** Distribution of road-transport NOx per capita before and after the log transformation (25 countries, 225 observations). The top row shows the histogram with a kernel density estimate; the bottom row shows the normal Q-Q plot. In levels (left), the distribution is strongly right-skewed (skewness 1.56) with a long upper tail, and the Q-Q points bend sharply away from the line at the top. After taking logs (right), the distribution is close to symmetric (skewness -0.07) and the Q-Q points follow the line over most of the range; a small group of low-emission observations and the highest few values remain slightly off the line. This supports using ln Y as the main outcome.

## Appendix 4: Exclusion of Luxembourg


Over the analysed period, Luxembourg's road-transport NOx emissions per capita were always the highest among all countries. They were not only slightly higher: in 2016 they were about 5.5 times the median of the other countries, and they remained higher than the highest of the other countries in every year (see the table below). This deviation can partly be attributed to Luxembourg's historically lower fuel taxes compared to its neighbouring countries. According to the OECD (2025), approximately 75% of road fuel sold in Luxembourg was purchased for vehicles not registered in the country. As national road-transport emissions are attributed on the basis of fuel sold within a country rather than fuel consumed by its residents, this creates a methodological mismatch between the reported road-transport emissions and the composition of the domestically registered passenger-car fleet. Luxembourg's reported emissions per capita may therefore be less representative of changes in its domestic fleet.


Furthermore, the country started to raise its fuel taxes in 2019 (OECD, 2025), and its per-capita emissions fell by 79% between 2016 and 2024. Much of this fall came before EVs were common: by 2019, emissions per capita had already dropped by about a third (from 15.9 to 10.4 kg), while the EV share was still only 0.5%. Based on these methodological considerations, we decided to exclude Luxembourg from our main analysis. Results that include Luxembourg are reported in Table 2.


```python
# APPENDIX 4: Luxembourg vs the other countries, road-transport NOx per capita
Ycol = "Road transport emissions per capita (kg)"

lux = (df_all[df_all["Country"] == "Luxembourg"]
       .set_index("Year")[Ycol])
others = (df_all[df_all["Country"] != "Luxembourg"]
          .groupby("Year")[Ycol].agg(["median", "max"]))

app4 = pd.DataFrame({
    "Luxembourg (kg per capita)": lux,
    "Median of other countries (kg)": others["median"],
    "Highest of other countries (kg)": others["max"],
})
app4["Ratio to median"] = app4["Luxembourg (kg per capita)"] / app4["Median of other countries (kg)"]

print(f"Highest ratio to the median: {app4['Ratio to median'].max():.2f}x "
      f"({app4['Ratio to median'].idxmax()})")
print(f"Luxembourg per-capita NOx falls from {lux.loc[2016]:.2f} kg (2016) to {lux.loc[2024]:.2f} kg (2024), "
      f"i.e. {100*(1 - lux.loc[2024]/lux.loc[2016]):.0f}%")
display(app4.round(2))
```

    Highest ratio to the median: 5.49x (2016)
    Luxembourg per-capita NOx falls from 15.91 kg (2016) to 3.35 kg (2024), i.e. 79%



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Luxembourg (kg per capita)</th>
      <th>Median of other countries (kg)</th>
      <th>Highest of other countries (kg)</th>
      <th>Ratio to median</th>
    </tr>
    <tr>
      <th>Year</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2016</th>
      <td>15.91</td>
      <td>2.90</td>
      <td>6.97</td>
      <td>5.49</td>
    </tr>
    <tr>
      <th>2017</th>
      <td>13.66</td>
      <td>2.81</td>
      <td>6.57</td>
      <td>4.86</td>
    </tr>
    <tr>
      <th>2018</th>
      <td>11.72</td>
      <td>2.76</td>
      <td>6.06</td>
      <td>4.25</td>
    </tr>
    <tr>
      <th>2019</th>
      <td>10.39</td>
      <td>2.50</td>
      <td>5.46</td>
      <td>4.16</td>
    </tr>
    <tr>
      <th>2020</th>
      <td>6.76</td>
      <td>2.26</td>
      <td>4.05</td>
      <td>2.99</td>
    </tr>
    <tr>
      <th>2021</th>
      <td>6.25</td>
      <td>2.10</td>
      <td>3.89</td>
      <td>2.98</td>
    </tr>
    <tr>
      <th>2022</th>
      <td>4.90</td>
      <td>1.99</td>
      <td>3.69</td>
      <td>2.46</td>
    </tr>
    <tr>
      <th>2023</th>
      <td>4.13</td>
      <td>1.87</td>
      <td>3.63</td>
      <td>2.21</td>
    </tr>
    <tr>
      <th>2024</th>
      <td>3.35</td>
      <td>1.82</td>
      <td>3.32</td>
      <td>1.84</td>
    </tr>
  </tbody>
</table>
</div>


**Appendix 4.** Luxembourg's road-transport NOx per capita compared with the other countries, 2016-2024. In every year Luxembourg's per-capita emissions are the highest in the sample, up to about 5.5 times the median of the other countries (2016), although the gap narrows to 1.8 times by 2024. This reflects how emissions are attributed: national road-transport emissions are counted where fuel is sold, and roughly three-quarters of road fuel sold in Luxembourg is bought by non-residents (OECD, 2025). Dividing these emissions by the small resident population therefore does not measure the emissions of Luxembourg's own car fleet, which is why the country is excluded from the main analysis.

## Appendix 5: Correlation between EV share of passenger cars and NOx emissions within all observed countries


```python
# APPENDIX 5: within-country correlation between EV share and road-transport NOx per capita
rows = [(c, g[X].corr(g[Y])) for c, g in df.groupby("Country")]
corr = pd.DataFrame(rows, columns=["Country", "Pearson r"])
corr["R2"] = corr["Pearson r"] ** 2
corr = corr.sort_values("Pearson r").reset_index(drop=True)

strong = corr["R2"] > 0.5
neg_strong = strong & (corr["Pearson r"] < 0)
print(f"Countries: {len(corr)} | r < 0: {(corr['Pearson r'] < 0).sum()} | "
      f"R2 > 0.5: {strong.sum()} (of which negative: {neg_strong.sum()})")
print("Positive correlations:", corr.loc[corr["Pearson r"] > 0, ["Country", "Pearson r"]]
      .round(3).to_dict("records"))
print("Weakest (R2 < 0.5):", corr.loc[~strong, ["Country", "Pearson r"]].round(3).to_dict("records"))
display(corr.round(3))

colors = np.where(corr["Pearson r"] < 0, "#2F4565", "#C83C23")
fig = go.Figure(go.Bar(
    y=corr["Country"], x=corr["Pearson r"], orientation="h",
    marker=dict(color=colors, line=dict(color="rgba(77,56,45,0.55)", width=0.7)),
    customdata=corr[["R2"]].to_numpy(),
    hovertemplate="<b>%{y}</b><br>Pearson r: %{x:.3f}<br>R\u00b2: %{customdata[0]:.2f}<extra></extra>"))
for xv in (-np.sqrt(0.5), np.sqrt(0.5)):
    fig.add_vline(x=xv, line=dict(color="grey", dash="dash", width=1))
fig.add_annotation(x=-np.sqrt(0.5), y=1.02, yref="paper", text="R\u00b2 = 0.5", showarrow=False,
                   font=dict(size=11, color="grey"))
fig.add_annotation(x=np.sqrt(0.5), y=1.02, yref="paper", text="R\u00b2 = 0.5", showarrow=False,
                   font=dict(size=11, color="grey"))
fig.update_layout(
    template="plotly_white", showlegend=False, height=700,
    title=dict(text="Within-country correlation between EV share and road NOx per capita, 2016-2024",
               x=0.04, xanchor="left", font=dict(size=20, color="#2F4565")),
    xaxis=dict(title="Pearson correlation coefficient (r)", range=[-1, 1],
               gridcolor="rgba(210,218,230,0.70)", zeroline=True),
    yaxis=dict(title=None, automargin=True),
    margin=dict(l=110, r=45, t=100, b=60))
fig.show()
```

    Countries: 25 | r < 0: 23 | R2 > 0.5: 21 (of which negative: 19)
    Positive correlations: [{'Country': 'Croatia', 'Pearson r': 0.754}, {'Country': 'Romania', 'Pearson r': 0.878}]
    Weakest (R2 < 0.5): [{'Country': 'Bulgaria', 'Pearson r': -0.664}, {'Country': 'Slovenia', 'Pearson r': -0.661}, {'Country': 'Hungary', 'Pearson r': -0.34}, {'Country': 'Greece', 'Pearson r': -0.298}]



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Country</th>
      <th>Pearson r</th>
      <th>R2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Norway</td>
      <td>-0.969</td>
      <td>0.938</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Lithuania</td>
      <td>-0.951</td>
      <td>0.905</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Estonia</td>
      <td>-0.931</td>
      <td>0.868</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Netherlands</td>
      <td>-0.898</td>
      <td>0.807</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Germany</td>
      <td>-0.856</td>
      <td>0.733</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Finland</td>
      <td>-0.854</td>
      <td>0.730</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Sweden</td>
      <td>-0.848</td>
      <td>0.718</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Latvia</td>
      <td>-0.845</td>
      <td>0.713</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Austria</td>
      <td>-0.835</td>
      <td>0.698</td>
    </tr>
    <tr>
      <th>9</th>
      <td>France</td>
      <td>-0.831</td>
      <td>0.691</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Poland</td>
      <td>-0.822</td>
      <td>0.675</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Spain</td>
      <td>-0.819</td>
      <td>0.671</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Italy</td>
      <td>-0.804</td>
      <td>0.646</td>
    </tr>
    <tr>
      <th>13</th>
      <td>Czechia</td>
      <td>-0.786</td>
      <td>0.617</td>
    </tr>
    <tr>
      <th>14</th>
      <td>Denmark</td>
      <td>-0.778</td>
      <td>0.605</td>
    </tr>
    <tr>
      <th>15</th>
      <td>Ireland</td>
      <td>-0.772</td>
      <td>0.596</td>
    </tr>
    <tr>
      <th>16</th>
      <td>Belgium</td>
      <td>-0.753</td>
      <td>0.568</td>
    </tr>
    <tr>
      <th>17</th>
      <td>Malta</td>
      <td>-0.741</td>
      <td>0.549</td>
    </tr>
    <tr>
      <th>18</th>
      <td>Portugal</td>
      <td>-0.729</td>
      <td>0.532</td>
    </tr>
    <tr>
      <th>19</th>
      <td>Bulgaria</td>
      <td>-0.664</td>
      <td>0.442</td>
    </tr>
    <tr>
      <th>20</th>
      <td>Slovenia</td>
      <td>-0.661</td>
      <td>0.437</td>
    </tr>
    <tr>
      <th>21</th>
      <td>Hungary</td>
      <td>-0.340</td>
      <td>0.115</td>
    </tr>
    <tr>
      <th>22</th>
      <td>Greece</td>
      <td>-0.298</td>
      <td>0.089</td>
    </tr>
    <tr>
      <th>23</th>
      <td>Croatia</td>
      <td>0.754</td>
      <td>0.568</td>
    </tr>
    <tr>
      <th>24</th>
      <td>Romania</td>
      <td>0.878</td>
      <td>0.770</td>
    </tr>
  </tbody>
</table>
</div>




**Appendix 5.** Within-country correlation between EV share and road-transport NOx per capita over 2016–2024, one Pearson coefficient per country (nine observations each). Blue bars are negative correlations and red bars positive ones; the dashed lines mark R² = 0.5, so a bar beyond a line means that EV share alone accounts for more than half of the country's variation in NOx per capita. The correlation is negative in 23 of the 25 countries and strongly so in most of them: 19 countries lie beyond the dashed line, from Norway (r = −0.97) and Lithuania (−0.95) to Portugal (−0.73). Bulgaria and Slovenia are weaker (R² = 0.44), and Hungary and Greece show little association (r = −0.34 and −0.30). The only positive correlations are in Croatia (r = 0.75) and Romania (r = 0.88). These are descriptive correlations of two trending series within each country, not causal effects. Hover over a bar to read the country's correlation coefficient (r) and R².

## Appendix 6: Timing test by extending our regression model to include leads and lags of EV share


```python
# APPENDIX 6: timing test with leads and lags of EV share (ln Y, no interaction)
dfl = base.sort_values(["Country", "Year"]).copy()
dfl["EVlag"] = dfl.groupby("Country")["EV"].shift(1)
dfl["EVlead"] = dfl.groupby("Country")["EV"].shift(-1)
dfl = dfl.dropna(subset=["EVlag", "EVlead"])          # common sample 2017-2023

forms = {
    "Baseline":   f"lnY ~ EV + {ctrls}",
    "Lead":       f"lnY ~ EV + EVlead + {ctrls}",
    "Lag":        f"lnY ~ EV + EVlag + {ctrls}",
    "Lead + lag": f"lnY ~ EV + EVlead + EVlag + {ctrls}",
}
fits_t = {k: fitcl(f, dfl) for k, f in forms.items()}

display(summary_col(
    list(fits_t.values()), stars=True, model_names=list(fits_t.keys()),
    regressor_order=["EV", "EVlead", "EVlag"], drop_omitted=True,
    info_dict={"N": lambda r: f"{int(r.nobs)}"},    float_format="%.4f"))

tt = fits_t["Lead + lag"].t_test("EV + EVlead + EVlag = 0")
print(f"Sum of the three coefficients (lead + current + lag): {float(np.squeeze(tt.effect)):.4f} "
      f"(s.e. {float(np.squeeze(tt.sd)):.4f}, p = {float(np.squeeze(tt.pvalue)):.3f})")
```


<table class="simpletable">
<tr>
         <td></td>         <th>Baseline</th>    <th>Lead</th>       <th>Lag</th>    <th>Lead + lag</th>
</tr>
<tr>
  <th>EV</th>             <td>-0.0248***</td>  <td>0.0288</td>  <td>-0.0938***</td>   <td>-0.0321</td> 
</tr>
<tr>
  <th></th>                <td>(0.0074)</td>  <td>(0.0269)</td>  <td>(0.0329)</td>   <td>(0.0519)</td> 
</tr>
<tr>
  <th>EVlead</th>              <td></td>      <td>-0.0469*</td>      <td></td>        <td>-0.0269</td> 
</tr>
<tr>
  <th></th>                    <td></td>      <td>(0.0256)</td>      <td></td>       <td>(0.0299)</td> 
</tr>
<tr>
  <th>EVlag</th>               <td></td>          <td></td>      <td>0.0841**</td>    <td>0.0463</td>  
</tr>
<tr>
  <th></th>                    <td></td>          <td></td>      <td>(0.0365)</td>   <td>(0.0310)</td> 
</tr>
<tr>
  <th>R-squared</th>        <td>0.9506</td>    <td>0.9525</td>    <td>0.9525</td>     <td>0.9527</td>  
</tr>
<tr>
  <th>R-squared Adj.</th>   <td>0.9386</td>    <td>0.9405</td>    <td>0.9405</td>     <td>0.9404</td>  
</tr>
<tr>
  <th>N</th>                  <td>175</td>       <td>175</td>       <td>175</td>        <td>175</td>   
</tr>
</table><br/>
Standard errors in parentheses.<br/>
* p<.1, ** p<.05, ***p<.01


    Sum of the three coefficients (lead + current + lag): -0.0127 (s.e. 0.0042, p = 0.003)


**Appendix 6.** Timing test: ln Y regressed on current EV share with and without next year's EV share (lead) and last year's EV share (lag), on the common sample 2017–2023 (25 countries, 175 observations). All columns include the controls, country and year fixed effects; standard errors clustered by country are in parentheses (* p<0.1, ** p<0.05, *** p<0.01). A significant coefficient on the lead would be a warning sign, because next year's EV share cannot cause this year's emissions. Adding the lead turns the current coefficient positive and insignificant (0.029), while the lead is negative and marginally significant (−0.047). Adding the lag gives offsetting coefficients of opposite signs (−0.094 and +0.084), which is typical of highly correlated regressors, since EV share is very persistent. With both, none of the three coefficients is individually significant, but their sum (−0.0127, s.e. 0.0042, p = 0.003) remains negative and significant, at about half the size of the baseline coefficient (−0.0248). The test is therefore not passed cleanly, and common trends, anticipation or reverse causality cannot be ruled out.

## Appendix 7: Regression model M5 including urbanisation as an interaction term


```python
# APPENDIX 7: M5 with urbanisation as interaction term (ln Y), clustered standard errors
res7 = fitcl("lnY ~ EV * Urbc + EPSt + GDPk + C(Country) + C(Year)", base)

def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""

labels = {"EV": "EV share (at average urbanisation)",
          "Urbc": "Urbanisation (centred)",
          "EV:Urbc": "EV share x urbanisation",
          "EPSt": "Transport EPS (lagged)",
          "GDPk": "GDP per capita (per $1,000)"}
rows = [{"Variable": lab,
         "Coefficient": f"{res7.params[k]:.4f}{stars(res7.pvalues[k])}",
         "Std. error (clustered)": f"({res7.bse[k]:.4f})",
         "p-value": f"{res7.pvalues[k]:.3f}"} for k, lab in labels.items()]
rows += [{"Variable": "Country fixed effects", "Coefficient": "Yes", "Std. error (clustered)": "", "p-value": ""},
         {"Variable": "Year fixed effects", "Coefficient": "Yes", "Std. error (clustered)": "", "p-value": ""},
         {"Variable": "Observations", "Coefficient": f"{int(res7.nobs)}", "Std. error (clustered)": "", "p-value": ""},
         {"Variable": "R-squared", "Coefficient": f"{res7.rsquared:.3f}", "Std. error (clustered)": "", "p-value": ""}]
display(pd.DataFrame(rows))

pars = list(res7.params.index)
me = []
for lab, q in [("10th percentile", .10), ("Median", .50), ("90th percentile", .90)]:
    z = base["Urbc"].quantile(q)
    R = np.zeros(len(pars)); R[pars.index("EV")] = 1; R[pars.index("EV:Urbc")] = z
    t = res7.t_test(R)
    b = float(np.squeeze(t.effect)); lo, hi = np.squeeze(t.conf_int())
    me.append({"Urbanisation level": lab, "Centred urbanisation (pp)": round(z, 2),
               "Effect of +1 pp EV share (%)": 100 * (np.exp(b) - 1),
               "CI low": 100 * (np.exp(lo) - 1), "CI high": 100 * (np.exp(hi) - 1),
               "p-value": float(np.squeeze(t.pvalue))})
display(pd.DataFrame(me).round(3))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Variable</th>
      <th>Coefficient</th>
      <th>Std. error (clustered)</th>
      <th>p-value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>EV share (at average urbanisation)</td>
      <td>-0.0157</td>
      <td>(0.0147)</td>
      <td>0.285</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Urbanisation (centred)</td>
      <td>-0.0774*</td>
      <td>(0.0458)</td>
      <td>0.091</td>
    </tr>
    <tr>
      <th>2</th>
      <td>EV share x urbanisation</td>
      <td>-0.0008</td>
      <td>(0.0011)</td>
      <td>0.478</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Transport EPS (lagged)</td>
      <td>-0.0707**</td>
      <td>(0.0353)</td>
      <td>0.045</td>
    </tr>
    <tr>
      <th>4</th>
      <td>GDP per capita (per $1,000)</td>
      <td>0.0046</td>
      <td>(0.0050)</td>
      <td>0.354</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Country fixed effects</td>
      <td>Yes</td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <th>6</th>
      <td>Year fixed effects</td>
      <td>Yes</td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <th>7</th>
      <td>Observations</td>
      <td>225</td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <th>8</th>
      <td>R-squared</td>
      <td>0.938</td>
      <td></td>
      <td></td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Urbanisation level</th>
      <th>Centred urbanisation (pp)</th>
      <th>Effect of +1 pp EV share (%)</th>
      <th>CI low</th>
      <th>CI high</th>
      <th>p-value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>10th percentile</td>
      <td>-16.80</td>
      <td>-0.296</td>
      <td>-6.374</td>
      <td>6.177</td>
      <td>0.926</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Median</td>
      <td>-0.73</td>
      <td>-1.504</td>
      <td>-4.437</td>
      <td>1.518</td>
      <td>0.326</td>
    </tr>
    <tr>
      <th>2</th>
      <td>90th percentile</td>
      <td>14.97</td>
      <td>-2.670</td>
      <td>-3.795</td>
      <td>-1.533</td>
      <td>0.000</td>
    </tr>
  </tbody>
</table>
</div>


**Appendix 7.** Heterogeneity by urbanisation: ln Y regressed on EV share, urbanisation and their interaction, with the controls, country and year fixed effects (25 countries, 225 observations). Standard errors clustered by country are in parentheses (* p<0.1, ** p<0.05, *** p<0.01). Urbanisation is centred, so the EV coefficient (−0.0157) measures the effect of a one percentage point higher EV share at average urbanisation and is not directly comparable to the −0.0247 of the main model without interaction. The interaction term is small and insignificant (−0.0008, p = 0.478), which means that a Wald test on the interaction finds no evidence that the association varies with urbanisation.
