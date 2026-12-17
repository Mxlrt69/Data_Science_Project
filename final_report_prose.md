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

## Choosing the direction of our drive: Correlation analysis

To choose the initial direction for our exploration, we start by looking at what our data tells us. Examining both variables independently reveals that the log-transformed NOx decreases over time (Figure 2a) while EV shares increase, even though the latter remain close to zero in most countries (Figure 2b).

The scatter plot (Figure 3) illustrates the relationship between the two variables across all countries and years. It reveals a slightly negative trend, indicating that a higher EV share is associated with lower NOx emissions, in line with our initial hypothesis. At the same time, the R-squared of the relationship is 0.02: only 2% of the observed variation in NOx emissions is explained by the linear relationship with EV share. This is helpful, but not quite what we expected. It is not surprising, though: countries differ strongly in baseline emissions, so a comparison across countries mostly reflects other differences.

Interestingly, the correlation within individual countries is much stronger. Interestingly, the correlation within individual countries is much stronger. In 19 of the 25 countries, EV share alone explains more than 50% of the variation in NOx emissions, with a negative sign (see Appendix 5), while two countries, Croatia and Romania, show a positive correlation. This is a first hint that country-specific conditions have a big influence on the relationship between our two variables. It motivates our approach: we add controls and compare each country only with itself over time, using country fixed effects.


**Figure 2a.** Road-transport NOx emissions per capita (natural log of kg per inhabitant) across the 25 countries of the main sample, 2016–2024. Each dot is one country in one year; the boxes show the quartiles, the solid line the median and the dashed line the mean. To avoid a heavy legend, hover over a dot with your mouse to see the country, the year and the value, and over the top of a year to see its summary statistics. *Source: EEA (emissions), World Bank (population).*

**Figure 2b.** Share of electric vehicles in the passenger-car fleet (%) by country, 2016–2024. Use the play button or the slider to move through the years, and hover over a country to see its name and value. The scale is the same for all years, so the colours can be compared over time. Luxembourg is shown on the map but excluded from the main regressions. *Source: EEA/European Commission car-fleet data.*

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


**Table 1.** Association between EV share and road-transport NOx emissions per capita (ln), 25 countries, 2016–2024. Each column adds one layer: controls (M2), country fixed effects (M3), year fixed effects (M4) and urbanisation (M5). The coefficient on EV share is the change in ln emissions for one more percentage point of EV share: -0.0247 in M5 corresponds to about -2.4% per percentage point. R² of models with fixed effects includes the explanatory power of the dummies, so it is not comparable with M1 and M2. The model with the EV × urbanisation interaction is in Appendix 7.

## Checking the map: Robustness of our findings


To make sure that we are on the right road, we test the robustness of our main model including all controls and fixed effects (M5 without interaction).


As summarised in Table 2, the negative relationship between EV share and NOx emissions is robust to using alternative samples and functional forms: it holds when Luxembourg is included (−2.6%), when any single country is dropped (−2.2% to −4.4%) or any two countries (−2.0% to −6.5%), when 2020 and/or 2021 are excluded (about −2.4% to −2.5%) and in a model in kilograms. Without Norway, the estimate is even larger (−4.4%). However, applying a wild cluster bootstrap to account for the relatively small number of countries raises the p-value from below 0.001 to about 0.21, so the choice of inference method influences the result.


A timing test, which extends the model with leads and lags of EV share, tells us that future EV share is correlated with current NOx emissions (lead coefficient = −0.047, marginally significant). With both a lead and a lag the individual coefficients are no longer significant, but their sum stays negative and significant (−0.013), about half the size of the baseline coefficient. The test is therefore not passed cleanly: it hints at remaining endogeneity, such as unobserved country-specific time trends of both variables (see Appendix 6).


To summarise, the tests show that the direction and approximate size of the average association are robust, but its statistical significance is not. The size depends on Norway, which accounts for most high EV shares, so we should be very careful with interpreting the association as a causal relationship.

**Table 2.** Robustness of the association between EV share and road-transport NOx emissions per capita (M5 without interaction). The effect is the percentage change in emissions for one more percentage point of EV share (kg for the level-level model). "Leaving out one or two countries" reports the range of all 25 and all 300 estimates, which includes the case without Norway. The wild cluster bootstrap (9,999 draws) gives a p-value but no confidence interval.

**Table 2 (graphical form).** The same results as Table 2 in graphical form: the dots are estimates with 95% confidence intervals (clustered standard errors), and the orange bars show the range of estimates when one or two countries are left out. The effect is negative in every case, and larger without Norway. The level-level and wild-bootstrap rows of the table are not shown because they use a different unit or have no interval.

## Following the curves as they come: Double machine learning

Keeping the previous results in the trunk of our car, we are ready for another step on our drive to investigate potential causality. So far, our control variables entered the models linearly. Double machine learning (DML) relaxes this assumption by estimating the relationship flexibly.

As Figure 4 summarises, the association between EV share and NOx emissions keeps its negative sign with different learners (−2.7% with a linear benchmark, −1.3% with random forest and −1.2% with gradient boosting), but it is insignificant with Lasso (−0.2%). The flexible tree-based learners give estimates about half as large as our baseline, so the linear model may overestimate the strength of the association.

What DML does not enable us to do is to relax unconfoundedness. To learn more about this, we move on.

**Figure 4.** Effect of one more percentage point of EV share on road-transport NOx per capita (ln Y, 25 countries) estimated by double machine learning, with 95% confidence intervals (standard errors clustered by country). The linear learner is the benchmark; the Lasso uses squared and interaction terms of the controls; the random forest and gradient boosting are not tuned. Estimates are the median over five random splits of the countries. The EV-share model fits poorly for most learners (R² below zero except for the random forest), so the controls predict EV adoption badly.

## Can we trust the road signs? Analysing sensitivity


To claim a causal effect, we would need to control for all variables that influence both EV share and NOx emissions. Because there are endless potential confounders, we can never be sure about this. What we can do is test how sensitive our model is to omitted confounders (Cinelli and Hazlett, 2020).


As shown in Table 3, an unobserved confounder would have to explain about 36% of the residual variance of both EV share and NOx emissions to bring the estimate exactly to zero. A confounder explaining about 26% of both would already be enough to make the estimate statistically insignificant at the 5% level. To judge whether such strengths are plausible, we use urbanisation as a benchmark, as it is our observed control with the highest explanatory power. Figure 5 shows that even a confounder three times as strong as urbanisation would not bring the coefficient to zero: it would reduce it from −2.4% to about −1.0%. These calculations use conventional standard errors, and unobserved factors such as fleet renewal could be stronger than our benchmarks. The sign is therefore robust to moderate confounding, but this does not show that confounding is absent.

**Table 3.** Sensitivity of the ln Y estimate to unobserved confounding (Cinelli and Hazlett, 2020), 25 countries. The estimate and its standard error are shown both with conventional (OLS) and country-clustered standard errors. The partial R² of EV share with the outcome is the share of the residual variance of NOx emissions explained by EV share, given the controls. The robustness values (RV) give the strength an unobserved confounder would need, measured as the share of residual variance it explains with both EV share and the outcome: RV q = 1 is the value that drives the coefficient exactly to zero, and RV q = 1, α = .05 is the value that makes it statistically insignificant at the 5% level.

**Figure 5.** Sensitivity of the ln Y estimate to unobserved confounding (Cinelli and Hazlett, 2020). The grey contours show the adjusted EV-share coefficient as a confounder gains strength, measured by its partial R² with EV share (x-axis) and with the outcome (y-axis). The magenta dashed curve marks where the adjusted estimate reaches zero. The black triangle is the observed estimate; the red diamonds are benchmarks for a confounder one, two or three times as strong as an observed control (transport EPS, GDP per capita, urbanisation), on both axes. Even a confounder three times as strong as urbanisation would only bring the estimate to -0.95% per percentage point, well short of zero.

## One last ascent before arriving: Analysing heterogeneity


On the last miles of our road trip, we look into heterogeneity. The relationship between EV share and NOx emissions might not be uniform across all contexts: as mentioned above, it could be moderated by urbanisation. Interestingly, our analysis provides insufficient evidence to support this hypothesis. The negative interaction coefficient of −0.0008 in the interaction model (see Appendix 7) suggests that the negative association becomes stronger as urbanisation increases, but it is not statistically significant (Figure 6). With clustered standard errors, the association is significant at the 90th percentile of urbanisation (−2.7%) but not at the median (−1.5%) or the 10th percentile (−0.3%), and without Norway the three values are almost identical. We therefore find insufficient evidence that urbanisation moderates the relationship between EV share and NOx emissions per capita. However, this does not allow us to rule out such heterogeneity.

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

**Appendix 3.** Distribution of road-transport NOx per capita before and after the log transformation (25 countries, 225 observations). The top row shows the histogram with a kernel density estimate; the bottom row shows the normal Q-Q plot. In levels (left), the distribution is strongly right-skewed (skewness 1.56) with a long upper tail, and the Q-Q points bend sharply away from the line at the top. After taking logs (right), the distribution is close to symmetric (skewness -0.07) and the Q-Q points follow the line over most of the range; a small group of low-emission observations and the highest few values remain slightly off the line. This supports using ln Y as the main outcome.

## Appendix 4: Exclusion of Luxembourg


Over the analysed period, Luxembourg's road-transport NOx emissions per capita were always the highest among all countries. They were not only slightly higher: in 2016 they were about 5.5 times the median of the other countries, and they remained higher than the highest of the other countries in every year (see the table below). This deviation can partly be attributed to Luxembourg's historically lower fuel taxes compared to its neighbouring countries. According to the OECD (2025), approximately 75% of road fuel sold in Luxembourg was purchased for vehicles not registered in the country. As national road-transport emissions are attributed on the basis of fuel sold within a country rather than fuel consumed by its residents, this creates a methodological mismatch between the reported road-transport emissions and the composition of the domestically registered passenger-car fleet. Luxembourg's reported emissions per capita may therefore be less representative of changes in its domestic fleet.


Furthermore, the country started to raise its fuel taxes in 2019 (OECD, 2025), and its per-capita emissions fell by 79% between 2016 and 2024. Much of this fall came before EVs were common: by 2019, emissions per capita had already dropped by about a third (from 15.9 to 10.4 kg), while the EV share was still only 0.5%. Based on these methodological considerations, we decided to exclude Luxembourg from our main analysis. Results that include Luxembourg are reported in Table 2.

**Appendix 4.** Luxembourg's road-transport NOx per capita compared with the other countries, 2016-2024. In every year Luxembourg's per-capita emissions are the highest in the sample, up to about 5.5 times the median of the other countries (2016), although the gap narrows to 1.8 times by 2024. This reflects how emissions are attributed: national road-transport emissions are counted where fuel is sold, and roughly three-quarters of road fuel sold in Luxembourg is bought by non-residents (OECD, 2025). Dividing these emissions by the small resident population therefore does not measure the emissions of Luxembourg's own car fleet, which is why the country is excluded from the main analysis.

## Appendix 5: Correlation between EV share of passenger cars and NOx emissions within all observed countries

**Appendix 5.** Within-country correlation between EV share and road-transport NOx per capita over 2016–2024, one Pearson coefficient per country (nine observations each). Blue bars are negative correlations and red bars positive ones; the dashed lines mark R² = 0.5, so a bar beyond a line means that EV share alone accounts for more than half of the country's variation in NOx per capita. The correlation is negative in 23 of the 25 countries and strongly so in most of them: 19 countries lie beyond the dashed line, from Norway (r = −0.97) and Lithuania (−0.95) to Portugal (−0.73). Bulgaria and Slovenia are weaker (R² = 0.44), and Hungary and Greece show little association (r = −0.34 and −0.30). The only positive correlations are in Croatia (r = 0.75) and Romania (r = 0.88). These are descriptive correlations of two trending series within each country, not causal effects. Hover over a bar to read the country's correlation coefficient (r) and R².

## Appendix 6: Timing test by extending our regression model to include leads and lags of EV share

**Appendix 6.** Timing test: ln Y regressed on current EV share with and without next year's EV share (lead) and last year's EV share (lag), on the common sample 2017–2023 (25 countries, 175 observations). All columns include the controls, country and year fixed effects; standard errors clustered by country are in parentheses (* p<0.1, ** p<0.05, *** p<0.01). A significant coefficient on the lead would be a warning sign, because next year's EV share cannot cause this year's emissions. Adding the lead turns the current coefficient positive and insignificant (0.029), while the lead is negative and marginally significant (−0.047). Adding the lag gives offsetting coefficients of opposite signs (−0.094 and +0.084), which is typical of highly correlated regressors, since EV share is very persistent. With both, none of the three coefficients is individually significant, but their sum (−0.0127, s.e. 0.0042, p = 0.003) remains negative and significant, at about half the size of the baseline coefficient (−0.0248). The test is therefore not passed cleanly, and common trends, anticipation or reverse causality cannot be ruled out.

## Appendix 7: Regression model M5 including urbanisation as an interaction term

**Appendix 7.** Heterogeneity by urbanisation: ln Y regressed on EV share, urbanisation and their interaction, with the controls, country and year fixed effects (25 countries, 225 observations). Standard errors clustered by country are in parentheses (* p<0.1, ** p<0.05, *** p<0.01). Urbanisation is centred, so the EV coefficient (−0.0157) measures the effect of a one percentage point higher EV share at average urbanisation and is not directly comparable to the −0.0247 of the main model without interaction. The interaction term is small and insignificant (−0.0008, p = 0.478), which means that a Wald test on the interaction finds no evidence that the association varies with urbanisation.
