"""Run all tests in the tests directory."""

import os
import pytest
import sys

if __name__ == "__main__":
    test_dir = os.path.dirname(os.path.abspath(__file__))
    sys.exit(pytest.main(["-v", test_dir]))
