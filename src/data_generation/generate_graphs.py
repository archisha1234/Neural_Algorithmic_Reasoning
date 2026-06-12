import networkx as nx


def generate_graph(
    n_nodes=20,
    edge_prob=0.2
):
    """
    Generate random Erdos-Renyi graph.
    """

    return nx.erdos_renyi_graph(
        n=n_nodes,
        p=edge_prob
    )