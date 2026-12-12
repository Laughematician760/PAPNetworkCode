import networkx as nx 

import numpy as np

import scipy as sp

from scipy.optimize import linprog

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

    ##########Transition matrix check function##########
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


          
     
#Prune the types with max time-till-deadline and noncompatible environment

def packet_type_constructor(network):
     flow_dict = network.graph["flows"]
     nodes = list(network.nodes)
     packet_type_list = []
     for flow in flow_dict:
          source_node = flow_dict[flow]["source"]
          deadline_dict = flow_dict[flow]["deadline"]                      # NEW
          max_ttd = max(deadline_dict.values())
          for node in nodes:
               if nx.has_path(network, source_node, node) and node != flow_dict[flow]["destination"]:
                    shortest_path_val = nx.shortest_path_length(network, source_node, node)
                    for i in range(1, max_ttd - shortest_path_val +1):
                         for j in network.graph["environment_states"]:
                              if node == source_node and i == max_ttd and deadline_dict[j] != max_ttd:
                                   continue                                                         
                              packet_type_list += [(flow, node, i, j)]
     return packet_type_list
                         

##########Packet Action Constructor##########
def packet_action(network, packet_type_list): 
     packet_type_action_dict = {}
     for packet_type in packet_type_list:
          node = packet_type[1]
          env_state = packet_type[3]
          link_list = network.out_edges(node)
          packet_action_list = [("hold", 0)]
          if not list(link_list):
               raise ValueError(f"Node {node!r} is a dead end node")
          else:
               for link in link_list:
                    for energy in [ x for x in network.edges[link]["success_prob"][env_state].keys() if x != 0]:
                         packet_action_list += [(link, energy)]
          packet_type_action_dict[packet_type] = packet_action_list
     return packet_type_action_dict




##########C(p) constructor##########
##########Leaves in the environment states for each packet type that gets collected##########
def packet_type_link_checker(network, p_1, p_2):
     return network.has_edge(p_2[1], p_1[1])


def C_of_p(packet_type, packet_type_list, network):
     flow_of_packet_type = packet_type[0]
     node_of_packet_type = packet_type[1]
     ttd_of_packet_type = packet_type[2]
     same_node_C_of_packet_type = [p for p in packet_type_list if p[0] == flow_of_packet_type and node_of_packet_type == p[1] and p[2] - 1 == ttd_of_packet_type]
     neighbors_C_of_packet_type = [p for p in packet_type_list if p[0] == flow_of_packet_type and packet_type_link_checker(network, packet_type, p) and ttd_of_packet_type == p[2] - 1]
     contributing_list = same_node_C_of_packet_type + neighbors_C_of_packet_type
     return contributing_list


##########D_f constructor##########

def one_link_from_reward(network, packet_type_list):
     flows = network.graph["flows"]
     flow_dest_dict = {f: flows[f]["destination"] for f in flows}
     one_away_dict = {f: [] for f in flows}
     for packet in packet_type_list:
          if network.has_edge(packet[1], flow_dest_dict[packet[0]]):
               one_away_dict[packet[0]].append(packet)
     return one_away_dict







##########Indexing for the LP##########
def variable_indexing(packet_type_list, packet_action_dict):
     variable_to_index_dict = {}
     for p in packet_type_list:
          for a in packet_action_dict[p]:
               variable_to_index_dict[(p, a)] = len(variable_to_index_dict)
     index_to_variable_dict = {col: key for key, col in variable_to_index_dict.items()}
     return variable_to_index_dict, index_to_variable_dict


##########LP Constructor##########


##########Objective Function Coefficient Constructor##########
def objective_function_c_vector(network, packet_type_list,  index_to_variable_dict):
     one_away_dict = one_link_from_reward(network, packet_type_list)
     c = np.zeros(len(index_to_variable_dict))
     flows_dict = network.graph["flows"]
     
     for i in index_to_variable_dict:
          packet_pair = index_to_variable_dict[i]
          flow = index_to_variable_dict[i][0][0]
          packet_node = packet_pair[0][1]
          action = packet_pair[1]
          packet_flow = packet_pair[0][0]
          packet_env_state = packet_pair[0][3]
          packet_dest_node = flows_dict[packet_flow]["destination"]
          if packet_pair[0] not in one_away_dict[flow] or packet_pair[1][0] == "hold" or packet_pair[1][0][1] != packet_dest_node:
               c[i] = 0
          else:
               link = (packet_node, packet_dest_node)
               reward = flows_dict[packet_flow]["reward"][packet_env_state]
               succ_prob = network.edges[link]["success_prob"][packet_env_state][action[1]]
               c[i] = -reward*succ_prob

     return c 
##########Helpers to Energy Constraint Inequality Matrix##########
def energy_constraint_vector(network):
     node_list = list(network.nodes)
     return [network.nodes[node]["energy_constr"] for node in node_list]

def node_index_dict(network):
     node_list = list(network.nodes)
     node_to_index_dict = {}
     for i in range(len(node_list)):
          node_to_index_dict[node_list[i]] = i
     index_to_node_dict = {i: node for node, i in node_to_index_dict.items()}
     return index_to_node_dict, node_to_index_dict

##########Constructor for Energy Constraint Inequality Matrix##########
def energy_constraint_inequality_matrix(index_to_variable_dict, node_to_index_dict):
     A_ub = []
     for node in node_to_index_dict:
          energy_coeff_list = []
          for i in index_to_variable_dict:
               packet_action_pair = index_to_variable_dict[i]
               if packet_action_pair[0][1] == node:
                    energy_coeff_list += [packet_action_pair[1][1]]
               else: 
                    energy_coeff_list += [0]
          A_ub.append(energy_coeff_list)
     return np.array(A_ub)


##########Constructor For Flow Equations##########

###########Helper Functions for Flow Equations##########
def action_success_prob(network, action, env_state):
     if action[0] == "hold":
          return 0
     else:
          link = action[0]
          energy = action[1]
          succ_prob = network.edges[link]["success_prob"][env_state][energy] 
     return succ_prob

def flow_eqn_matrix_row(network, packet_type, packet_type_list, packet_action_dict, variable_to_index_dict):
     row = np.zeros(len(variable_to_index_dict))
     for a in packet_action_dict[packet_type]:
          row[variable_to_index_dict[(packet_type, a)]] = 1
     C_p = C_of_p(packet_type, packet_type_list, network)
     for p_prime in C_p:
          y_prime = p_prime[3]
          P = network.graph["transition_matrix"][y_prime][packet_type[3]]
          if packet_type[1] == p_prime[1]:
               for a_prime in packet_action_dict[p_prime]:
                    row[variable_to_index_dict[(p_prime, a_prime)]] -= P*(1-action_success_prob(network, a_prime, y_prime))
          else:
               for a_prime in packet_action_dict[p_prime]:
                    if a_prime[0] != "hold" and a_prime[0][1] == packet_type[1]:
                         row[variable_to_index_dict[(p_prime, a_prime)]] -= P*action_success_prob(network, a_prime, y_prime)

     return row


def flow_eqn_rhs(network, packet_type, psi):
     v = packet_type[1]
     y = packet_type[3]
     f = packet_type[0]
     flows = network.graph["flows"]
     if v == flows[f]["source"] and packet_type[2] == flows[f]["deadline"][y]:
          return flows[f]["arrival_rate"][y]*psi[y]
     else:
          return 0

def flow_balance_constraints(network, packet_type_list, packet_action_dict, variable_to_index_dict):
     psi = stationary_distribution(network.graph["transition_matrix"])
     rows = []
     rhs = []
     for packet_type in packet_type_list:
          rows.append(flow_eqn_matrix_row(network, packet_type, packet_type_list, packet_action_dict, variable_to_index_dict))
          rhs.append(flow_eqn_rhs(network, packet_type, psi))
     return np.array(rows), np.array(rhs)


def LP_solution(network):
     packet_type_list = packet_type_constructor(network)
     packet_action_dict = packet_action(network, packet_type_list)
     variable_to_index_dict, index_to_variable_dict = variable_indexing(packet_type_list, packet_action_dict)
     c = objective_function_c_vector(network, packet_type_list,  index_to_variable_dict)
     b_ub = energy_constraint_vector(network)
     index_to_node_dict, node_to_index_dict = node_index_dict(network)
     A_ub = energy_constraint_inequality_matrix(index_to_variable_dict, node_to_index_dict)
     A_eq, b_eq = flow_balance_constraints(network, packet_type_list, packet_action_dict, variable_to_index_dict)
     res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
     if res.status !=0:
          raise ValueError(f"LP not solved: {res.message}")
     else:
          return res, packet_type_list, packet_action_dict, variable_to_index_dict


def optimal_policy(res, packet_type_list, packet_action_dict, variable_to_index_dict):
     policy_dict = {}
     for p in packet_type_list:
          Q_denominator = 0
          for a in packet_action_dict[p]:
               Q_denominator += res.x[variable_to_index_dict[(p, a)]]
          policy_dict[p] = {}
          if Q_denominator > 1e-12:
               for a in packet_action_dict[p]:
                    policy_dict[p][a] = res.x[variable_to_index_dict[(p, a)]] / Q_denominator
          else:
               for a in packet_action_dict[p]:
                    if a == ("hold", 0):
                         policy_dict[p][a] = 1
                    else:
                         policy_dict[p][a] = 0
     return policy_dict



##########Line Network Inputs (Section 6 of the paper)##########
def line_network_inputs(k):
     input_dict = {}
     node_list = ["A"] + [str(i) for i in range(1, k + 1)] + ["B"]
     input_dict["nodes"] = {}
     for node in node_list:
          input_dict["nodes"][node] = 0.5
     input_dict["links"] = []
     for i in range(len(node_list) - 1):
          input_dict["links"] += [(node_list[i], node_list[i + 1])]
          input_dict["links"] += [(node_list[i + 1], node_list[i])]
     input_dict["env_states"] = [0, 1]
     input_dict["transition_matrix"] = np.array([[0.8, 0.2],
                                                 [0.3, 0.7]])
     input_dict["energy_sets"] = {0: [0, 1], 1: [0, 1]}
     input_dict["flows"] = {"f1": {"source": "A", "destination": "B", "deadline": {0: k + 1, 1: k + 1}, "reward": {0: 1, 1: 1.5}, "arrival_rate": {0: 0.4, 1: 0.3}},
                            "f2": {"source": "B", "destination": "A", "deadline": {0: k + 1, 1: k + 1}, "reward": {0: 1, 1: 1}, "arrival_rate": {0: 0.3, 1: 0.2}}}
     input_dict["success_prob"] = {}
     for link in input_dict["links"]:
          input_dict["success_prob"][link] = {0: {0: 0, 1: 0.8}, 1: {0: 0, 1: 0.4}}
     return input_dict


##########Experiments##########
if __name__ == "__main__":
     # Small example: print the optimal policy
     input_dict = line_network_inputs(1)
     network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
     res, packet_type_list, packet_action_dict, variable_to_index_dict = LP_solution(network)
     policy = optimal_policy(res, packet_type_list, packet_action_dict, variable_to_index_dict)
     print("Line network with k = 1: optimal reward =", round(-res.fun, 4))
     for p in policy:
          print(p, {a: round(float(policy[p][a]), 3) for a in policy[p]})

     # Timing experiment: k = 0, ..., 40
     print()
     print("k   packet types   variables   reward     build+solve (ms)")
     for k in range(0, 41):
          input_dict = line_network_inputs(k)
          start = time.perf_counter()
          network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
          res, packet_type_list, packet_action_dict, variable_to_index_dict = LP_solution(network)
          policy = optimal_policy(res, packet_type_list, packet_action_dict, variable_to_index_dict)
          elapsed_ms = (time.perf_counter() - start) * 1000
          print(f"{k:<4}{len(packet_type_list):<15}{len(variable_to_index_dict):<12}{-res.fun:<11.4f}{elapsed_ms:.1f}")
          


















                         






















     





     
     










                    
                    

          


     













    ##########For Immediate Testing##########      
if __name__ == "__main__":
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


     input_dict = good_inputs()

     network = packet_network_constructor(input_dict["nodes"], input_dict["links"], input_dict["env_states"], input_dict["transition_matrix"], input_dict["energy_sets"], input_dict["flows"], input_dict["success_prob"])
     packet_type_list = packet_type_constructor(network)
     packet_actions = packet_action(network, packet_type_list)


     print(packet_actions)

     




     