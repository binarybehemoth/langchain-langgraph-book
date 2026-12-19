"""Run the project's tests: python run_tests.py"""
import sys

import pytest

sys.exit(pytest.main(["-q", "--no-header", "-p",
                      "no:cacheprovider", "tests"]))
