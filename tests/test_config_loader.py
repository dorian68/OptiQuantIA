import codecs
import tempfile
import unittest
from pathlib import Path

from utils.config import load_config


class TestConfigLoader(unittest.TestCase):
    def test_load_config_accepts_utf8_bom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_bytes(codecs.BOM_UTF8 + b'{"example": 1}')
            config = load_config(path)
            self.assertEqual(config["example"], 1)


if __name__ == "__main__":
    unittest.main()
