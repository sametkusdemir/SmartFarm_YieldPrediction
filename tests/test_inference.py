import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inference import YieldPredictor


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = YieldPredictor()

    def data(self, temp=20, pesticide=121):
        return dict(Item="Maize", Continent="Europe",
                    average_rain_fall_mm_per_year=1485, avg_temp=temp,
                    pesticides_tonnes=pesticide)

    def test_pesticide_preserved(self):
        row = self.predictor.preprocess_input(self.data(pesticide=121))
        self.assertEqual(row["pesticides_tonnes"].iloc[0], 121)

    def test_temperature_categories(self):
        for temp, expected in [(14.99, (0, 0)), (15, (0, 1)),
                               (25, (0, 1)), (25.01, (1, 0))]:
            with self.subTest(temp=temp):
                row = self.predictor.preprocess_input(self.data(temp=temp)).iloc[0]
                self.assertEqual((row["Temp_Category_Hot"], row["Temp_Category_Mild"]), expected)

    def test_model_schema(self):
        frame = self.predictor.preprocess_input(self.data())
        self.assertEqual(list(frame.columns), self.predictor.model_columns)
        self.assertEqual(frame["Item_Maize"].iloc[0], 1)
        self.assertEqual(frame["Continent_Europe"].iloc[0], 1)
        self.assertAlmostEqual(frame["Rain_Temp_Ratio"].iloc[0], 1485/20)
        self.assertGreater(self.predictor.predict(self.data()), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.predictor.preprocess_input(self.data(temp=0))
        with self.assertRaises(ValueError):
            self.predictor.preprocess_input(self.data(pesticide=-1))


if __name__ == "__main__":
    unittest.main()
