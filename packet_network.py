import networkx as nx 

import numpy as np

import scipy as sp

import math

def transition_matrix_check(P):
     P = np.asarray(P, dtype=float)
     if P.ndim != 2:
        raise ValueError("Transition matrix must be two dimensional") 
     if P.shape[0] != P.shape[1]:
        raise ValueError("Transition_matrix must be a square matrix")
     if (P < 0).any():
        raise ValueError("Entries of the transition matrix must be nonnegative.")
     if not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("Rows of the transition matrix must sum to 1.")
     return P


def packet_network_constructor(nodes, links, env_states, transition_matrix, energy_sets, flows, success_prob):
    network = nx.DiGraph()
    l = len(env_states)

    ##########Transition matrix check function
    transition_matrix = transition_matrix_check(transition_matrix)

    if transition_matrix.shape[0] != l or transition_matrix.shape[1] != l:
            raise ValueError("Each dimension of transition_matrix must be equal to the number of environment states.")

    ##########Environment state checks##########
    if set(env_states) != set(range(0, l)):
         raise ValueError("environment states must be equal to 0, ..., len(env_states) - 1")
    for state in env_states:
        if not isinstance(state, int):
             raise ValueError("Environment states must be integers")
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
        
    
    
    ##########energy constraint checks###########
    for name, energy_constr in nodes.items():
        if energy_constr < 0: 
             raise ValueError("Nodal energy constraints must be nonnegative.")
        network.add_node(name, energy_constr = energy_constr)

###########link checks##########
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

##########flow checks##########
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
         
##########deadline checks###########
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

###########success probability checks##########
    if set(success_prob.keys()) != set(links):
         raise ValueError("Links in success_prob do not match with the links of the graph")
    for link, state_dict in success_prob.items():
        if set(state_dict.keys()) != set(env_states):
            raise ValueError("Middle dictionary keys in success_prob do not equal env_states")
        for env_state, energy_dict in state_dict.items():
            if set(energy_dict.keys()) != set(energy_sets[env_state]):
                 raise ValueError(f"The keys of {energy_dict!r} in success_prob do not match with the possible energy levels in its environment state")
            if energy_dict[0] != 0:
                 raise ValueError(f"Energy level 0 in {energy_dict!r} does not have success probability 0")
            if not all(0 <= x <= 1 for x in list(energy_dict.values())):
                 raise ValueError("There is a success probability that is not between 0 and 1")
        network.edges[link]["success_prob"] = state_dict
              

    return network




##########Stationary Probabilities Calculator##########

def stationary_distribution(P):
    P =  transition_matrix_check(P)
    l = P.shape[0]
    A = P.T - np.eye(l)
    A[l-1] = [1]*l
    if np.linalg.matrix_rank(A) < l:
         raise ValueError("Matrix does not have full rank")
    b = np.zeros(l)
    b[-1] = 1
    result = np.linalg.solve(A, b)
    return result




##########Packet States Constructor##########


          
     
#Prune the types with max time-till-deadline and noncompatible environment state

def packet_type_constructor(network):
     flow_dict = network.graph["flows"]
     nodes = list(network.nodes)
     packet_type_list = []
     for flow in flow_dict:
          source_node = flow_dict[flow]["source"]
          max_ttd = max(flow_dict[flow]["deadline"].values())
          for node in nodes:
               if nx.has_path(network, source_node, node) and node != flow_dict[flow]["destination"]:
                    shortest_path_val = nx.shortest_path_length(network, source_node, node)
                    for i in range(1, max_ttd - shortest_path_val +1):
                         for j in network.graph["environment_states"]:
                              packet_type_list += [(flow, node, i, j)]
     return packet_type_list 


     
     
          

     


     
     



        

#########Example for testing##########



#if __name__ == "__main__":

     