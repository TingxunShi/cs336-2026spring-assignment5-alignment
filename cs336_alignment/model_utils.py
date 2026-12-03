import torch
from transformers import PreTrainedModel


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False
) -> dict[str, torch.Tensor]:
    """
    Computes the log probabilities of the response tokens given the input tokens.

    Args:
        model (PreTrainedModel): HuggingFace model used for scoring
        input_ids (torch.Tensor): shape `(batch_size, sequence_length)`, concatenated prompt + response token
        as produced by the tokenization method.
        labels (torch.Tensor): shape `(batch_size, sequence_length)`, labels as produced by the tokenization method.
        return_token_entropy (bool): If True, also return the entropy of the token distribution for each token.
    Returns:
        dict[str, torch.Tensor]: Include the following keys.
            - `log_probs`: shape `(batch_size, sequence_length)`, conditional log-probabilities $\\log p_{\\theta}(x_t|x_{<t})$.
            - `token_entropy`: optional, shape `(batch_size, sequence_length)`, per-token entropy for each position
            (present only if `return_token_entropy` is True).
    """
    
    outputs = model(input_ids=input_ids, labels=labels)
    logits = outputs.logits
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    # Gather the log probabilities of the true labels
    label_log_probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    result = {"log_probs": label_log_probs}

    if return_token_entropy:
        token_entropy = -torch.sum(torch.exp(log_probs) * log_probs, dim=-1)
        result["token_entropy"] = token_entropy

    return result
