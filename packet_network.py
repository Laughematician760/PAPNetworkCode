import networkx as nx 

import numpy as np

import scipy as sp

import math


def packet_network_constructor(nodes, links):
    network = nx.DiGraph()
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
    G = packet_network_constructor({"A": 5.0, "B": math.inf, "C": 3.0}, [("A", "B"), ("A", "B")])
    print(G.nodes(data=True))
    print(G.has_edge("A", "B"), G.has_edge("B", "A"))