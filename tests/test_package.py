import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "aqfactor_eval"

FORBIDDEN = (
    "E:/",
    "E:\\",
    "stock_data_cache",
    "aq_factor_cache",
    "aq_minute",
    "tushare",
    "tdxpy",
    "config.settings",
    "open_source/aqbt_eval",
    "f:/stock",
    "matplotlib",
    "plotly",
    "bokeh",
)


class PackageHygieneTests(unittest.TestCase):
    def test_source_has_no_private_paths_or_vendor_dependencies(self):
        py_files = sorted(SRC.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for p in py_files:
            text = p.read_text(encoding="utf-8")
            low = text.lower()
            for bad in FORBIDDEN:
                self.assertNotIn(bad.lower(), low, f"{p.name} contains {bad!r}")

    def test_pyproject_core_dependencies_only(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "aqfactor-eval"', text)
        self.assertIn("numpy", text)
        self.assertIn("pandas", text)
        for bad in ("tushare", "tdxpy", "polars", "duckdb", "scipy",
                    "matplotlib", "plotly", "bokeh"):
            self.assertNotIn(f'"{bad}', text.lower())

    def test_license_and_docs_exist(self):
        self.assertTrue((ROOT / "LICENSE").is_file())
        self.assertTrue((ROOT / "README.md").is_file())
        self.assertTrue((ROOT / "docs" / "methodology.md").is_file())
        self.assertTrue((ROOT / ".github" / "workflows" / "ci.yml").is_file())


if __name__ == "__main__":
    unittest.main()
