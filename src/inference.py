"""Inference with exactly the same features as the trained XGBoost model."""
import math
import pandas as pd
import xgboost as xgb
import config


class YieldPredictor:
    def __init__(self):
        self.model = xgb.XGBRegressor()
        self.model.load_model(config.MODEL_PATH)
        # Feature names are embedded in the JSON model.
        self.model_columns = self.model.get_booster().feature_names
        if not self.model_columns:
            raise ValueError("Model feature names are missing.")

    def preprocess_input(self, data: dict) -> pd.DataFrame:
        """Reproduce the training notebook's feature engineering."""
        item, continent = data["Item"], data["Continent"]
        if item not in config.ITEMS or continent not in config.CONTINENTS:
            raise ValueError("Geçersiz ürün veya kıta.")

        rain = float(data["average_rain_fall_mm_per_year"])
        temp = float(data["avg_temp"])
        pesticide = float(data["pesticides_tonnes"])
        if not all(map(math.isfinite, (rain, temp, pesticide))):
            raise ValueError("Sayısal girdiler sonlu olmalıdır.")
        if rain < 0 or pesticide < 0 or temp == 0:
            raise ValueError("Yağış ve pestisit negatif, sıcaklık sıfır olamaz.")

        # The training notebook encoded Cool, Mild, Hot with drop_first=True.
        category = "Cool" if temp < 15 else "Mild" if temp <= 25 else "Hot"
        row = {column: 0.0 for column in self.model_columns}
        row.update({
            "average_rain_fall_mm_per_year": rain,
            "pesticides_tonnes": pesticide,
            "avg_temp": temp,
            "Rain_Temp_Ratio": rain / temp,
        })
        for column in (f"Item_{item}", f"Continent_{continent}", f"Temp_Category_{category}"):
            if column in row:
                row[column] = 1.0
        return pd.DataFrame([row], columns=self.model_columns)

    def predict(self, data: dict) -> float:
        processed = self.preprocess_input(data)
        return float(self.model.predict(processed)[0])
