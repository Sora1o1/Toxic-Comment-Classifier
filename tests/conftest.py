"""Pytest configuration and fixtures."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def sample_texts():
    """Sample texts for testing."""
    return [
        "This is a great comment!",
        "You are stupid and worthless.",
        "I disagree with your point, but I respect your opinion.",
        "Go kill yourself you idiot.",
        "Nice work on this project!",
    ]


@pytest.fixture(scope="session")
def sample_labels():
    """Sample labels for testing (matches sample_texts)."""
    import numpy as np
    return np.array([
        [0, 0, 0, 0, 0, 0],  # Non-toxic
        [1, 0, 0, 0, 1, 0],  # Toxic and insult
        [0, 0, 0, 0, 0, 0],  # Non-toxic
        [1, 1, 0, 1, 1, 0],  # Severely toxic
        [0, 0, 0, 0, 0, 0],  # Non-toxic
    ])
