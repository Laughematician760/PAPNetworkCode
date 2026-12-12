import pytest 

import numpy as np

from packet_network import stationary_distribution, packet_network_constructor, packet_type_constructor, packet_action, variable_indexing, objective_function_c_vector, one_link_from_reward, energy_constraint_vector, node_index_dict, energy_constraint_inequality_matrix

#Creates a valid example of a network as a dictionary for use in tests 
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


def test_good_constructor():
    input_dict = good_inputs()
    result = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

##########Transition matrix tests##########
def test_transition_sum_not_one():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], np.array([[0.9, 0.2], [0.5, 0.5]]), input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

def test_transition_not_square():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], np.array([[0.8, .1, .1], [.5, .3, .2]]), input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

def test_transition_positive_entries():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], np.array([[0.9, -0.1], [.5, .5]]), input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

##########Environment state tests##########

def test_env_states_not_int():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], [0, 1.0], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

def test_env_states_are_range():

    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], [1, 2], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])


def test_env_states_has_energy_levels():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], [0, 1], input_dict["transition_matrix"], {0: [0, 1], 1: []}, input_dict["flows"], input_dict["success_prob"])

def test_env_states_has_zero_energy():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], [0, 1], input_dict["transition_matrix"], {0: [0, 1], 1: [1]}, input_dict["flows"], input_dict["success_prob"])

def test_env_states_has_nonneg_energy():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], [0, 1], input_dict["transition_matrix"], {0: [0, 1], 1: [0, -1]}, input_dict["flows"], input_dict["success_prob"])

##########Energy Constraint Checks##########

def test_node_energy_constr_nonneg():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor({"A": .5, "B": -.5}, input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

##########Link Checks##########
def test_invalid_initial_node():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], [("C", "B"), ("B", "A")], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])


def test_invalid_end_node():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], [("A", "B"), ("B", "D")], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

def test_no_loops():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], [("B", "B"), ("B", "A")], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

def test_no_repeated_links():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], [("A", "B"), ("A", "B")], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])

##########Flow Checks##########

def test_flow_source_is_valid():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "C", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

def test_flow_dest_is_valid():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "D", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

def test_flow_source_and_dest_unequal():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

def test_arrival_env_equals_env_states():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 2: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

def test_ttd_env_equals_env_states():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 3: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

def test_reward_env_equals_env_states():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 10: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

#########Time-Till-Deadline Tests##########

def test_ttd_not_int():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2.7, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

def test_ttd_nonneg():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: -2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

##########Reward Tests##########
def test_reward_nonneg():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: -1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

##########Arrival rate Test##########
def test_arrival_rate_nonneg():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], {"f1": {"source": "A", "destination": "B", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: -2}}, "f2":{"source": "B", "destination": "A", "deadline":{0: 2, 1: 1}, "reward": {0: 1, 1: 2}, "arrival_rate":{0: 1, 1: 2}}} , input_dict["success_prob"])

##########Success Probabilities Tests##########

def test_succ_prob_keys_equal_links():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], {("A", "B"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}, ("B", "C"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}})

def test_succ_prob_env_equal_env_states():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], {("A", "B"): {0: {0 : 0, 1: .5} , 2: {0:0, 1: 1}}, ("B", "A"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}})

def test_succ_prob_energy_sets_equal():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], {("A", "B"): {0: {0 : 0, 2: .5} , 1: {0:0, 1: 1}}, ("B", "A"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}})

def test_succ_prob_of_zero_is_zero():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], {("A", "B"): {0: {0 : 0, 1: .5} , 1: {0:.5, 1: 1}}, ("B", "A"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}})

def test_succ_probs_are_probs():
    input_dict = good_inputs()
    with pytest.raises(ValueError):
        packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], {("A", "B"): {0: {0 : 0, 1: .5} , 1: {0:0, 1: 1}}, ("B", "A"): {0: {0 : 0, 1: 7} , 1: {0:0, 1: 1}}})


###########Stationary Distribution Tests##########
def test_stationary_example():
    result = stationary_distribution([[0.9, 0.1], [0.5, 0.5]])
    assert result == pytest.approx([5/6, 1/6])

def test_rank_failure():
    with pytest.raises(ValueError):
        stationary_distribution([[1, 0], [0, 1]])


##########Packet Type Constructor Tests##########

def test_packet_type_output():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    result = len(packet_type_constructor(network))
    assert result == 8

##########Packet Action Tests#########

def test_packet_action_number():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    packet_type_list = packet_type_constructor(network)
    result = len(packet_action(network, packet_type_list)[('f1', 'A', 1, 0)])
    assert result == 2

def test_packet_action_hold():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    packet_type_list = packet_type_constructor(network)
    result = packet_action(network, packet_type_list)[('f1', 'A', 1, 0)]
    assert ("hold", 0) in result

#########Variable Indexing Tests##########

def test_len_of_indexing():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    packet_type_list = packet_type_constructor(network)
    packet_action_dict = packet_action(network, packet_type_list)
    result = variable_indexing(packet_type_list, packet_action_dict)
    assert len(result[0]) == len(result[1])

def test_variable_indexing():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    packet_type_list = packet_type_constructor(network)
    packet_action_dict = packet_action(network, packet_type_list)
    result = variable_indexing(packet_type_list, packet_action_dict)
    for i in range(len(result[0])):
        assert result[0][result[1][i]] == i


##########Objective Function Vector Tests##########
def test_objective_c_nonzero_vals():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    packet_type_list = packet_type_constructor(network)
    packet_action_dict = packet_action(network, packet_type_list)
    nonzero_index_packet_types = one_link_from_reward(network, packet_type_list)
    index_to_variable_dict = variable_indexing(packet_type_list, packet_action_dict)[1]
    reward_dict = {(0, 0): 0, (0, 1): 0, (1, 0): -.5, (1, 1): -2}
    result = objective_function_c_vector(network, packet_type_list, index_to_variable_dict)
    for i in range(len(result)):
        packet_pair = index_to_variable_dict[i]
        env_action_pair = (packet_pair[1][1], packet_pair[0][3])
        if env_action_pair[0] == 0:
            assert result[i] == pytest.approx(0)
        else:
            assert result[i] == pytest.approx(reward_dict[env_action_pair])

##########Test Energy Constraint Matrix##########

def test_energy_constraint_vector():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    result = energy_constraint_vector(network)
    assert result == pytest.approx([.5, .5])

def test_energy_constr_matrix_row_size():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    packet_type_list = packet_type_constructor(network)
    packet_action_dict = packet_action(network, packet_type_list)
    index_to_variable_dict =  variable_indexing(packet_type_list, packet_action_dict)[1]
    node_to_index_dict = node_index_dict(network)[1]
    result = energy_constraint_inequality_matrix(index_to_variable_dict, node_to_index_dict)
    assert result.shape[0] == 2

def test_energy_constr_matrix_column_size():
    input_dict = good_inputs()
    network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
    packet_type_list = packet_type_constructor(network)
    packet_action_dict = packet_action(network, packet_type_list)
    index_to_variable_dict =  variable_indexing(packet_type_list, packet_action_dict)[1]
    node_to_index_dict = node_index_dict(network)[1]
    result = energy_constraint_inequality_matrix(index_to_variable_dict, node_to_index_dict)
    assert result.shape[1] == len(index_to_variable_dict)





























