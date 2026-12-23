from pathlib import Path

# Resolve relative to the repository, regardless of the launch directory.
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "xgb_agriculture_model.json"

ITEMS = [
    'Maize', 'Potatoes', 'Rice, paddy', 'Sorghum',
    'Soybeans', 'Wheat', 'Cassava', 'Sweet potatoes', 'Yams', 'Plantains and others',
]
CONTINENTS = ['Africa', 'Asia', 'Europe', 'North America', 'Oceania', 'South America']
PAGE_TITLE = "Akıllı Tarım: Mahsul Verim Tahminleyicisi"
PAGE_ICON = "🚜"
