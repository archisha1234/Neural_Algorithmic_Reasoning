import torch


def generate_trace(
    model,
    graph_batch,
    start_token=1,
    eos_token=2,
    max_len=200
):

    model.eval()

    device = next(
        model.parameters()
    ).device

    tokens = torch.tensor(
        [[start_token]],
        device=device
    )

    with torch.no_grad():

        for _ in range(max_len):

            logits = model(
                tokens,
                graph_batch.x,
                graph_batch.edge_index,
                graph_batch.batch
            )

            next_token = (
                logits[:, -1]
                .argmax(-1)
                .item()
            )

            tokens = torch.cat(
                [
                    tokens,
                    torch.tensor(
                        [[next_token]],
                        device=device
                    )
                ],
                dim=1
            )

            if next_token == eos_token:
                break

    return tokens