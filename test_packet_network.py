import pytest 

import numpy as np

from packet_network import stationary_distribution


def test_stationary_example():
    result = stationary_distribution([[0.9, 0.1], [0.5, 0.5]])
    assert result == pytest.approx([5/6, 1/6])

def test_rank_failure():
    with pytest.raises(ValueError):
        stationary_distribution([[1, 0], [0, 1]])


