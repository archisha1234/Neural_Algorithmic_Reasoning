from collections import deque


class BFSExecutor:

    def __init__(self):
        self.reset()

    def reset(self):

        self.queue = deque()

        self.visited = set()

        self.distances = {}

    def execute(self, trace):

        self.reset()

        current_node = None

        for action in trace:

            tokens = action.split()

            op = tokens[0]

            if op == "PUSH":

                node = int(tokens[1])

                self.queue.append(node)

                if not self.visited:

                    self.visited.add(node)

                    self.distances[node] = 0

            elif op == "POP":

                current_node = int(tokens[1])

                if self.queue:
                    self.queue.popleft()

            elif op == "VISIT":

                node = int(tokens[1])

                if node not in self.visited:

                    self.visited.add(node)

                    self.distances[node] = (
                        self.distances[current_node] + 1
                    )

            elif op == "STOP":

                break

        return {
            "visited": self.visited,
            "distances": self.distances
        }