# Advanced Set 4 · What SAF premium would the environmental gains justify?

The basic LHR–BOS run puts the annual environmental saving at $2.48 million, of which about $2.41 million comes from health. That makes the mortality and valuation assumptions particularly important to the fuel decision. Section 12 calculates the saving for the same 730 cruise legs under alternative published inputs and gives a distribution of the maximum extra fuel price the saving would cover. All costs are in 2024 US dollars.

## How to reproduce it

Run Section 12 after the earlier notebook sections or run `python main.py data` from the project directory. The command produces both assessed folders. `Results_Advanced/numerical.dat` contains the central BAU and SAF results and the decision intervals. `impacts.json` also contains the input parameters, exposure and valuation percentiles and latitude weights. `SAF_break_even.png` plots the break-even price distribution. The three coursework maps come from the same Set 1 and Set 2 calculations in both assessments.

## From concentration to mortality

For each pollutant and populated cell $i$, let $P_i$ be its 2015 population, $r$ its assumed annual baseline mortality rate and $\Delta C_i$ the signed change relative to the no-route case. The annual excess mortality in that cell is

$$\Delta D_i = 0.65 P_i\, r\, [\exp(\beta \Delta C_i)-1],\qquad \beta=\ln(RR_{10})/10.$$

Sum over cells for each endpoint. This gives residents of each cell their own exposure before applying the risk function. A decrease in concentration can produce a negative contribution. The tutorial's rates are 490 respiratory deaths per million adults and 7,000 all-cause deaths per million adults per year. The 65% share aged 30 or above and these baseline rates are uniform assumptions. SAF receives 95% of the BAU change in each cell because the supplied chemistry calculation describes the response to NOₓ.

| Input | Central relative risk per 10 units | Published 95% limits | Exposure unit and endpoint |
|---|---:|---:|---|
| Ozone | 1.12 | 1.08–1.16 | ppbv, adult respiratory mortality. The course's annual mean is a proxy for the study's annual mean of daily maximum 8-hour ozone. [Turner et al. (2016)](https://doi.org/10.1164/rccm.201508-1633OC) |
| PM₂.₅ | 1.06 | 1.02–1.11 | µg/m³, adult all-cause mortality. Uses the average-exposure estimate. [Pope et al. (2002)](https://doi.org/10.1001/jama.287.9.1132) · [UK COMEAP, p. 31](https://assets.publishing.service.gov.uk/media/5a7480c4ed915d0e8bf18d05/COMEAP_long_term_exposure_to_air_pollution.pdf#page=39) |

The gridded log-linear approach gives a practical alternative to a full integrated exposure-response model in the handout. It matches the tutorial's two mortality endpoints. A cause-specific IER would require additional baseline disease and age data. The US cohort estimates are transferred to the global population. The course convention values the two endpoints separately. Some respiratory deaths can also contribute to all-cause mortality, so their sum cannot be interpreted as a count of unique people.

## From cruise NOₓ to climate impact

Köhler et al. calculated the global climate response to near-cruise emissions in 20° latitude bands. Weight their 100-year factors by the fuel burned in each band. The Set 1 cruise NOₓ index is uniform, so each fuel fraction is also an emitted NOₓ fraction. The LHR–BOS route lies entirely in the 40–60°N band. Its factor of 101 kg CO₂e/kg N becomes $101\times 14/46=30.74$ kg CO₂e/kg NO₂. The basic Lee factor is 34.7 on the same mass basis. The regional method gives 4,842 t CO₂e/year of BAU NOₓ impact, compared with 5,466 t in the basic assessment. CO₂ has GWP₁₀₀ of one. Contrails use the signed Set 3 result. The latitude bands average over longitude and season, and the two publications use different model backgrounds. [Köhler et al. (2013), Table 3](https://doi.org/10.1016/j.atmosenv.2012.09.013) · [Lee et al., Table 5](https://doi.org/10.1016/j.atmosenv.2020.117834)

## How the uncertainty reaches the fuel decision

1. Draw each pollutant's slope from a normal distribution on the log-risk scale, centred on its published coefficient. Its estimated standard error is $[\ln(RR_{hi})-\ln(RR_{lo})]/(2\times1.96\times10)$. The published confidence limits are rounded. The normal approximation admits occasional small negative slopes.
2. Draw one value of a statistical life (VSL) from a Weibull distribution. EPA's fit to valuation studies has a mean of $7.4 million and a standard deviation of $4.7 million in 2006 dollars. Applying the tutorial's income and price adjustment to the whole distribution gives a mean of $17.025 million in 2024 dollars. Its Weibull shape is 1.61315. This spread represents variation across valuation studies. It is one possible transfer to worldwide mortality. [US EPA, Guidelines for Preparing Economic Analyses, Appendix B](https://www.epa.gov/sites/production/files/2017-09/documents/ee-0568-22.pdf)
3. Evaluate both fuels with that draw. The two risk coefficients and VSL are sampled independently because a joint covariance is unavailable. Their realised values are shared across both fuels and every discount rate. Repeat 20,000 times using NumPy's generator with seed 42.
4. Evaluate each draw at near-term discount rates of 1.5%, 2.0% and 2.5%. EPA's 2020 emissions-year social costs of CO₂ are $340, $190 and $120/t in 2020 dollars. Multiplying by the tutorial's $226/190$ price conversion gives $404.42, $226.00 and $142.74/t in 2024 dollars. Each price already incorporates discounting. Applying each price to the GWP₁₀₀-equivalent climate total is the coursework valuation convention. [US EPA (2023), Table ES.1](https://www.epa.gov/system/files/documents/2023-12/epa_scghg_2023_report_final.pdf#page=10)

For a given draw, let $A$ be BAU environmental damage minus SAF environmental damage, $F$ the annual fuel mass and $\Delta p$ the additional price per kg of SAF. The switch has net benefit $A-F\Delta p$, and the break-even additional price is $A/F$. The specified doubling of fuel price means $\Delta p=0.79448$ USD/kg. A positive net benefit means the environmental saving pays for that price difference.

## Reading the LHR–BOS results

| Annual quantity, central inputs | Basic | Advanced at 2% |
|---|---:|---:|
| BAU ozone respiratory mortality | 1.338 | 1.157 |
| BAU PM₂.₅ all-cause mortality | 1.498 | 0.877 |
| Environmental saving from SAF | $2.476m | $1.787m |
| Additional fuel spend | $8.787m | $8.787m |
| Net benefit of SAF | −$6.311m | −$7.001m |
| Break-even additional price per kg | $0.224 | $0.162 |

The lower PM₂.₅ risk coefficient accounts for most of the change in avoided damage. At 2% the simulated median break-even premium is $0.141/kg. The middle 95% of simulations span $0.022–0.417/kg. Five of the 20,000 draws cover the coursework premium. The exact count in this small tail is sensitive to sampling. The centrally valued comparison uses the mean VSL and the published risk estimates, so it differs from the simulated median.

These intervals cover variation in the selected risk and valuation inputs. The population grid, baseline mortality rates, emission inventory and 2019 contrail weather are fixed. The archived response describes NOₓ-driven ozone and PM₂.₅ changes. The scenarios hold combustion CO₂ and contrail forcing fixed. Lifecycle carbon, SAF-induced contrail changes and the direct health effects of the sulphur and particle reductions require further data. The resulting premium threshold applies to the impacts represented in this assessment.
