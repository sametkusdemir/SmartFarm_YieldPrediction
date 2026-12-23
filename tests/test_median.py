import unittest
import pandas as pd
from scripts.median_reference import predict_median


class TestMedian(unittest.TestCase):
    def test_pair_crop_global_and_order(self):
        train = pd.DataFrame(dict(Item=list("aaab"), Continent=list("xxyy")))
        train["hg/ha_yield"] = [10, 20, 100, 200]
        test = pd.DataFrame(dict(Item=list("aca"), Continent=list("xxz")), index=[8,3,7])
        pred, count = predict_median(train, test)
        self.assertEqual(pred.to_dict(), {8: 15, 3: 60, 7: 20})
        self.assertEqual(count, 2)
