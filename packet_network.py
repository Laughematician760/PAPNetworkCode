import networkx as nx 

import numpy as np

import scipy as sp

import math


def packet_network_constructor(nodes, links, env_states, transition_matrix, energy_sets):
    network = nx.DiGraph()
    l = len(env_states)

    if transition_matrix.shape[0] != transition_matrix.shape[1]:
        raise ValueError(f"{transition_matrix!r} must be a square matrix")
    if (transition_matrix < 0).any():
        raise ValueError(f"Entries of the transition matrix must be nonnegative.")
    if not np.allclose(transition_matrix.sum(axis=1), 1.0):
        raise ValueError(f"Rows of the transition matrix must sum to 1.")
    if transition_matrix.shape[0] != l or transition_matrix.shape[1] != l:
        raise ValueError(f"Each dimension of transition_matrix must be equal to the number of environment states.")
    for state in env_states:
        if state not in energy_sets:
            raise ValueError(f"State {state!r} does not have an associated energy set.")
        if energy_sets[state] == []:
                raise ValueError(f"State {state!r} has no associated energy levels.")
        if 0 not in energy_sets[state]:
                raise ValueError(f"0 is not an avaialable energy level for {state!r}.")
        
    network.graph["environment_states"] = env_states
    network.graph["transition_matrix"] = transition_matrix
    network.graph["energy_sets"] = energy_sets
        
    
    
    
    for name, energy_constr in nodes.items():
        network.add_node(name, energy_constr = energy_constr)
    for initial_node, end_node in links:
        if initial_node not in nodes:
            raise ValueError(f"Node {initial_node!r} not in node set, so the link is invalid")
        if end_node not in nodes:
            raise ValueError(f"Node {end_node!r} not in node set, so the link is invalid")
        if network.has_edge(initial_node, end_node):
            raise ValueError(f"Link {(initial_node, end_node)!r} already exists in the network")
        network.add_edge(initial_node, end_node)

    

    return network


        





if __name__ == "__main__":
    M= np.array([[0.9, 0.1],
              [0.5, 0.5]])
    G = packet_network_constructor({"A": 5.0, "B": math.inf, "C": 3.0}, [("A", "B"), ("B", "C")], [0, 1] , M, {0: [0, 1, 2], 1: [0, 1]})
    print(G.nodes(data=True))
    print(G.has_edge("A", "B"), G.has_edge("B", "A"))