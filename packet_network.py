import networkx as nx 

import numpy as np

import scipy as sp

import math


def packet_network_constructor(nodes, links, env_states, transition_matrix, energy_sets, flows):
    network = nx.DiGraph()
    l = len(env_states)
    transition_matrix = np.array(transition_matrix)     
    if transition_matrix.shape[0] != transition_matrix.shape[1]:
        raise ValueError(f"{transition_matrix!r} must be a square matrix")
    if (transition_matrix < 0).any():
        raise ValueError(f"Entries of the transition matrix must be nonnegative.")
    if not np.allclose(transition_matrix.sum(axis=1), 1.0):
        raise ValueError(f"Rows of the transition matrix must sum to 1.")
    if transition_matrix.shape[0] != l or transition_matrix.shape[1] != l:
        raise ValueError(f"Each dimension of transition_matrix must be equal to the number of environment states.")
    if len(env_states) != len(set(env_states)):
         raise ValueError("Each environment state must correspond to a unique nonnegative integer")
    if set(env_states) != set(range(0, l)):
         raise ValueError("environment states must be equal to 0, ..., len(env_states) - 1")
    for state in env_states:
        if not isinstance(state, int) or state < 0:
             raise ValueError("Environment states must be nonnegative integers")
        if state not in energy_sets:
            raise ValueError(f"State {state!r} does not have an associated energy set.")
        if len(energy_sets[state]) == 0:
                raise ValueError(f"State {state!r} has no associated energy levels.")
        if 0 not in energy_sets[state]:
                raise ValueError(f"0 is not an avaialable energy level for {state!r}.")
        if not np.all(np.array(energy_sets[state]) >= 0):
             raise ValueError("Energy levels must be nonnegative")
             
        
    network.graph["environment_states"] = env_states
    network.graph["transition_matrix"] = transition_matrix
    network.graph["energy_sets"] = energy_sets
        
    
    
    
    for name, energy_constr in nodes.items():
        if energy_constr < 0: 
             raise ValueError("Nodal energy constraints must be nonnegative.")
        network.add_node(name, energy_constr = energy_constr)


    for initial_node, end_node in links:
        if initial_node not in nodes:
            raise ValueError(f"Node {initial_node!r} not in node set, so the link is invalid")
        if end_node not in nodes:
            raise ValueError(f"Node {end_node!r} not in node set, so the link is invalid")
        if initial_node == end_node:
             raise ValueError("No self-loops allowed")
        if network.has_edge(initial_node, end_node):
            raise ValueError(f"Link {(initial_node, end_node)!r} already exists in the network")
        network.add_edge(initial_node, end_node)


    for name, name_dict in flows.items():
         source = name_dict["source"]
         destination = name_dict["destination"]
         ttd = name_dict["deadline"]
         reward = name_dict["reward"]
         arrival_rate = name_dict["arrival_rate"]
         ttd_env_states = set(ttd.keys())
         reward_env_states = set(reward.keys())
         arrival_env_states = set(arrival_rate.keys())

         if source not in nodes:
              raise ValueError(f"{source!r} is not a node")
         if destination not in nodes:
              raise ValueError(f"{destination!r} is not a node")
         if destination == source:
              raise ValueError("Source and destination node cannot be the same")
         if arrival_env_states != set(env_states):
              raise ValueError("Arrival environment states must equal environmnent states")
         if ttd_env_states != set(env_states):
                       raise ValueError("Time-till-deadline environment states must equal environmnent states")
         if reward_env_states != set(env_states):
                       raise ValueError("Reward environment states must equal environmnent states")
         
              
         for d in ttd:
              if not isinstance(ttd[d], int) or not ttd[d] > 0:
                   raise ValueError("Time-till-deadlines must be positive integers")
         for r in reward:
              if reward[r] < 0:
                   raise ValueError("Rewards must be nonnegative")
         for rate in arrival_rate:
              if arrival_rate[rate] < 0:
                   raise ValueError("Arrival rates must be nonnegative")

    network.graph["flows"] = flows


         

              
        
         
              
    
         

    

    return network


        

#########Example for testing##########



if __name__ == "__main__":
    M= np.array([[0.9, 0.1],
              [0.5, 0.5]])
    G = packet_network_constructor({"A": 5.0, "B": math.inf, "C": 3.0}, [("A", "B"), ("B", "C")], [0, 1] , M, {0: [0, 1, 2], 1: [0, 1]})
    print(G.nodes(data=True))
    print(G.has_edge("A", "B"), G.has_edge("B", "A"))