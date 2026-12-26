import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


@pytest.fixture(scope="session")
def reader():
    from ar_wordsearch.letters import LetterReader
    return LetterReader()


@pytest.fixture(scope="session")
def examples():
    return ROOT / "data" / "examples"
