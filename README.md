# 🚜 SmartFarm: Crop Yield Estimation

SmartFarm is a Python machine learning prototype for estimating historical country-level crop yields using agricultural and climate features. It compares a Decision Tree baseline and XGBoost, and provides an interactive Streamlit demo.

## Data

The [Crop Yield Prediction dataset](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) contains 28,242 rows from 101 countries and 10 crops (1990–2013). The original preprocessing removes 2,310 exact duplicate rows, leaving 25,932 rows.

Features: crop, continent, annual rainfall, annual mean temperature, total annual country-level pesticide use, rainfall/temperature ratio and temperature category. The model does **not** use local soil, irrigation, fertilizer, or field-level management data. Its results are not field-specific forecasts or pesticide recommendations.

## Model evaluation

The original notebooks use an 80/20 random split. We also evaluated new models using the same inputs and XGBoost hyperparameters with two stricter holdouts.

| Model | Split | MAE (kg/da) | R² |
|---|---|---:|---:|
| Decision Tree | Random | 72.06 | 0.9495 |
| XGBoost (saved model, reproduced) | Random | 84.58 | 0.9586 |
| Decision Tree | 1990–2008 train; 2009–2013 test | 148.82 | 0.8978 |
| XGBoost (retrained) | 1990–2008 train; 2009–2013 test | 147.96 | 0.9096 |
| Decision Tree | 80 training countries; 21 held-out countries | 382.57 | 0.5618 |
| XGBoost (retrained) | 80 training countries; 21 held-out countries | 353.34 | 0.6541 |

The random test includes 3,183 of 5,187 observations whose country–crop–year combination also appears in training. Its results therefore overstate generalization to new regions. Higher R² does not mean higher classification accuracy; lower MAE is better. XGBoost's random-split MAE was worse than the baseline. The stricter splits are informative diagnostics, not evidence of real-world prospective farm-level accuracy.

The included application still uses the original saved XGBoost model; the new experiments do not replace it.

## Run locally

Python 3.12 was used for the review and tests.

```bash
git clone https://github.com/sametkusdemir/SmartFarm_YieldPrediction.git
cd SmartFarm_YieldPrediction
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

To reproduce the evaluation, download the original `yield_df.csv` from the dataset page and save it to `data/yield_df.csv`. Then run:

```bash
python scripts/review_validation.py data/yield_df.csv
```

## Project layout

- `notebooks/`: exploratory analysis and original model experiments.
- `models/`: trained XGBoost model and historical column metadata.
- `src/`: Streamlit application, model inference, configuration.
- `scripts/review_validation.py`: independent validation of the original approach.
- `tests/`: training/inference feature consistency tests.

Existing demo link: [Hugging Face Space](https://huggingface.co/spaces/sametkusdemir/SmartFarm-App). The hosted version has not been updated or verified as part of this local review.

## Next steps

- Compare against a simple historical crop/region baseline.
- Validate a chosen model on unseen years and countries, then report errors by crop.
- Add historical crop-specific yield reference ranges rather than a universal good/bad threshold.
- Explore Türkiye-specific data before attempting local field-level predictions.

Developer: Samet Kuşdemir · [LinkedIn](https://linkedin.com/in/sametkusdemir)

## Experiment log

The [Turkish experiment log](docs/deney-gunlugu.md) records the app fixes, the crop–continent median baseline, and the five-fold country evaluation, including why each step was taken and how to reproduce the results.
