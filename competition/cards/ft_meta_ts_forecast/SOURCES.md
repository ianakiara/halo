# Data sources and notices

The time-series input is [AutoGluon Chronos at eeecad0b](https://huggingface.co/datasets/autogluon/chronos_datasets/blob/eeecad0b82a8c237e212ce6f8d1abecb513e2cec/README.md), full revision `eeecad0b82a8c237e212ce6f8d1abecb513e2cec`. The following table covers all 16 source configurations. Except where noted, terms are the configuration-level declarations at this revision. This is a provenance record. Each upstream licensor retains its rights.

We selected windows, rounded values, introduced missingness and made synthetic examples by truncation, corruption, noise and level changes. We added instructions and targets. The [Monash Time Series Forecasting Archive](https://forecastingdata.org/) was prepared by Rakshitha Godahewa, Christoph Bergmeir, Geoff Webb, Rob J. Hyndman and Pablo Montero-Manso. Credit the original providers and these compilers for each Monash entry. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) applies to the cited archive versions. These sources do not endorse the derived benchmarks.

| Split | Chronos source | Attribution and recorded terms |
|---|---|---|
| Train | monash_fred_md | Federal Reserve Bank of St. Louis, FRED-MD, Monash archive, CC BY 4.0 |
| Train | m4_hourly | Makridakis M4 competition, [Monash hourly archive](https://doi.org/10.5281/zenodo.4656589), CC BY 4.0 |
| Train | m4_weekly | Makridakis M4 competition, [Monash weekly archive](https://doi.org/10.5281/zenodo.4656522), CC BY 4.0 |
| Train | monash_m3_monthly | Makridakis M3 competition, Monash archive, CC BY 4.0 |
| Train | ercot | Electric Reliability Council of Texas, [official historical loads](https://www.ercot.com/gridinfo/load/load_hist), [terms, section 5](https://www.ercot.com/help/terms) for public raw data in compilations and analyses |
| Train | monash_pedestrian_counts | City of Melbourne, Monash archive, CC BY 4.0 |
| Train | nn5 | NN5 competition, [Monash daily data with missing values](https://doi.org/10.5281/zenodo.4656110), CC BY 4.0 |
| Train | monash_covid_deaths | COVID-19 deaths series, Monash archive, CC BY 4.0 |
| Development | monash_m1_monthly | Makridakis M1 competition, Monash archive, CC BY 4.0 |
| Development | monash_electricity_weekly | UCI ElectricityLoadDiagrams, Monash archive, CC BY 4.0 |
| Test | monash_tourism_monthly | Tourism forecasting competition, Monash archive, CC BY 4.0 |
| Test | monash_hospital | Hospital admissions, Monash archive, CC BY 4.0 |
| Test | monash_kdd_cup_2018 | KDD Cup 2018, Monash archive, CC BY 4.0 |
| Test | exchange_rate | Guokun Lai et al., [exchange rate collection](https://github.com/laiguokun/multivariate-time-series-data/tree/master/exchange_rate), MIT per Chronos. Original notice unresolved, see below. |
| Test | taxi_1h | Amazon GluonTS, New York City taxi series, Apache-2.0 per Chronos |
| Test | wind_farms_daily | Wind farm production, Monash archive, CC BY 4.0 |

The three linked M4 and NN5 archives match all 414 hourly, 359 weekly and 111 daily series after conversion to float32, comparing complete sequences including missing positions as a multiset. The NN5 version with filled gaps fails this check. This identifies an archive version for attribution, without asserting that other publisher versions have identical terms.

For ERCOT, the 18 annual files cover 2004 through August 2021. All 154,854 complete Chronos hours matched all eight zones within 0.007 and three source rows of the expected position, accounting for rounding and daylight-saving changes. Eighteen hours have missing values. A direct multiset check after rounding both sources to cents and comparing as float32 matched 154,754 hours. These derived examples are our own analysis and transformations. ERCOT does not guarantee them. See [source digests and counts](source_matches.json).

## Prompts, completions and general questions

- [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) from Hugging Face H4 and THUNLP, MIT. [UltraChat notice](ULTRACHAT-LICENSE.txt).
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) from OpenAI, MIT. [GSM8K notice](GSM8K-LICENSE.txt).
- The revisions above pin future regeneration. The legacy replay receipt preserves aggregate counts and the byte hashes of its outputs. It does not establish historical source revisions. Responses came from [Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7), Apache-2.0.
- General-500 is a separate selection pack with SHA-256 `33fbbd655c6566a672537a535e2b30a9439f861002557df6b0d8b5cc3e143aa6`. It contains formatted questions from [MMLU](https://github.com/hendrycks/test) by Dan Hendrycks et al., [MIT notice](MMLU-LICENSE.txt), and [AQuA](https://github.com/google-deepmind/AQuA) from Google, [Apache notice](AQUA-NOTICE.txt). [Apache 2.0 license](Apache-2.0.txt).
- The separate confirmation protocol uses Monash [Rideshare](https://doi.org/10.5281/zenodo.5122232) and [Car Parts](https://doi.org/10.5281/zenodo.4656021) via the same pinned Chronos revision. The manifest records a digest for the derived examples. No additional rows are bundled.

## Publication check

Chronos lists MIT for `exchange_rate`. The referenced original repository supplied no matching license file at review time. Obtain the applicable notice or written terms from the rights holder before redistributing these windows. If that cannot be established, withhold those rows and evaluate both arms again on a new, separately pinned evaluation revision. The prepared 355-case input already withholds those 72 rows along with 23 rows in flagged groups. A changed evaluation set cannot inherit the 450-case result. Apply the source notices to the hosted cards as well.
