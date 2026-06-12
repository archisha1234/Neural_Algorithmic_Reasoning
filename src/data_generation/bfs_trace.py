from collections import deque


def bfs_trace(graph, start=0):
    """
    Generate symbolic BFS execution trace.

    Args:
        graph: NetworkX graph
        start: Starting node

    Returns:
        List of symbolic actions
    """

    visited = {start}
    q = deque([start])

    trace = [f"PUSH {start}"]

    while q:
        node = q.popleft()

        trace.append(f"POP {node}")

        for neighbor in sorted(graph.neighbors(node)):
            if neighbor not in visited:
                visited.add(neighbor)

                trace.append(f"VISIT {neighbor}")

                q.append(neighbor)

                trace.append(f"PUSH {neighbor}")

    trace.append("STOP")

    return trace