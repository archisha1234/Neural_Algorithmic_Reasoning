class TraceTokenizer:

    def __init__(self, max_nodes=100):

        self.token_to_id = {
            "<PAD>": 0,
            "<SOS>": 1,
            "<EOS>": 2,
            "PUSH": 3,
            "POP": 4,
            "VISIT": 5,
            "STOP": 6,
        }

        current = len(self.token_to_id)

        for node in range(max_nodes):

            self.token_to_id[str(node)] = current
            current += 1

        self.id_to_token = {
            v: k for k, v in self.token_to_id.items()
        }

    def encode(self, trace):

        ids = [self.token_to_id["<SOS>"]]

        for action in trace:

            parts = action.split()

            op = parts[0]

            ids.append(
                self.token_to_id[op]
            )

            if len(parts) > 1:

                ids.append(
                    self.token_to_id[
                        parts[1]
                    ]
                )

        ids.append(
            self.token_to_id["<EOS>"]
        )

        return ids

    def decode(self, ids):

        return [
            self.id_to_token[i]
            for i in ids
        ]