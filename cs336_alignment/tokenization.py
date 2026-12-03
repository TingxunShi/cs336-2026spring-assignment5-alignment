import torch

from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str], 
    output_strs: list[str], 
    tokenizer: PreTrainedTokenizerBase
) -> dict[str, torch.Tensor]:
    """
    Tokenizes the prompt and output separately, concatenates them together without inserting special tokens,
    and constructs a `response_mask`.

    Args:
        prompt_strs (list[str]): A list of prompt strings to be tokenized.
        output_strs (list[str]): A list of output strings to be tokenized.
        tokenizer (PreTrainedTokenizerBase): The tokenizer to use for tokenization.

    Returns:
        dict[str, torch.Tensor]: Include the following keys.
            - `input_ids`: torch.Tensor of shape (`batch_size, max(prompt_and_output_lens) - 1)`: the 
              concatenated input IDs of the tokenized prompt and output with the final token sliced off.
            - `labels`: torch.Tensor of shape (`batch_size, max(prompt_and_output_lens) - 1)`: shifted input
              ids, i.e., the input ids without the first token.
            - `response_mask`: torch.Tensor of shape (`batch_size, max(prompt_and_output_lens) - 1)`: a mask
              aligned with `labels` with value 1 where the corresponding token is part of the response and 0 otherwise.
    """
    # Tokenize prompts
    prompt_encodings = tokenizer(
        prompt_strs,
        padding=False,
        add_special_tokens=False,
    )

    # Tokenize outputs
    output_encodings = tokenizer(
        output_strs,
        padding=False,
        add_special_tokens=False,
    )

    sequences = []
    masks = []
    for prompt, output in zip(prompt_encodings["input_ids"], output_encodings["input_ids"]):
        sequences.append(torch.tensor(prompt + output, dtype=torch.long))
        masks.append(torch.tensor([False] * len(prompt) + [True] * len(output), dtype=torch.bool))

    padded_ids = pad_sequence(sequences, batch_first=True, padding_value=tokenizer.pad_token_id)
    padded_masks = pad_sequence(masks, batch_first=True, padding_value=False)

    input_ids = padded_ids[:, :-1]
    labels = padded_ids[:, 1:]
    response_mask = padded_masks[:, 1:]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask
    }
