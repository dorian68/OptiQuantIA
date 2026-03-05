import unittest

import pandas as pd

from engine.backtest_engine import run_backtest


class TestBacktestEngine(unittest.TestCase):
    def test_missing_signal_columns(self) -> None:
        index = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
        df = pd.DataFrame(
            {
                "open": [100, 101, 102, 103, 104],
                "high": [101, 102, 103, 104, 105],
                "low": [99, 100, 101, 102, 103],
                "close": [100, 101, 102, 103, 104],
                "volume": [10, 10, 10, 10, 10],
            },
            index=index,
        )

        config = {"backtest": {"initialCapital": 10000}}
        result = run_backtest({"TEST": df}, config)

        self.assertIn("equity_curve", result)
        self.assertEqual(len(result["trades"]), 0)


if __name__ == "__main__":
    unittest.main()
