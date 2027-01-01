"""The README's C++ quick start matches the sample that CI builds and runs."""

import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[2]


class ReadmeQuickStartTest(unittest.TestCase):
    def setUp(self):
        self.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_program_matches_sample(self):
        sample = (ROOT / "sample/cpp/quick_start.cpp").read_text(encoding="utf-8")
        blocks = re.findall(
            r"^```cpp\n(.*?)^```$", self.readme, re.DOTALL | re.MULTILINE
        )
        self.assertEqual(blocks, [sample])

    def test_pinned_tag_matches_version(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(
            re.findall(r"GIT_TAG (\S+)\)", self.readme),
            [f"v{config['project']['version']}"],
        )
