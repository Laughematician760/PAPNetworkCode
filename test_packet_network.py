import pytest 

import numpy as np

from packet_network import stationary_distribution, packet_network_constructor


def good_inputs():
    input_dict = {}
    input_dict["nodes"] = {"A": .5, "B": .5}
    input_dict["links"] = [("A", "B"), ("B", "A")]
    input_dict["env_states"] = [0, 1]
    input_dict["transition_matrix"] = np.array([[0.9, 0.1],
              [0.5, 0.5]])
    input_dict["energy_sets"] = {0: [0, 1], 1: [0, 1]}
    input_dict["flows"] = {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}}
    input_dict["success_prob"] = {("A", "B"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}, ("B", "A"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}}

    return input_dict


def test_stationary_example():
    result = stationary_distribution([[0.9, 0.1], [0.5, 0.5]])
    assert result == pytest.approx([5/6, 1/6])

def test_rank_failure():
    with pytest.raises(ValueError):
        stationary_distribution([[1, 0], [0, 1]])

def test_good_constructor():
    input_dict = good_inputs()
    result = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])



