import numpy as np
import torch

from torch.optim import Optimizer
from transformers import PreTrainedModel, PreTrainedTokenizer
from typing import Callable, Literal, Optional, Tuple

from cs336_alignment.model_utils import get_response_log_probs
from cs336_alignment.tokenization import tokenize_prompt_and_output


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute rewards for a list of rollout responses, along with metadata for
    the reward components.

    Args:
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            raw_rewards
                shape (rollout_batch_size,). Unnormalized rewards for each
                rollout response.
            metadata
                Reward statistics to log. At minimum, include the mean total
                and format rewards over the rollout batch.
    """
    scores = [reward_fn(rollout, gt) for rollout, gt in zip(rollout_responses, repeated_ground_truths)]
    raw_rewards = torch.tensor([score["reward"] for score in scores], dtype=torch.float32)
    metadata = {
        "mean_total_reward": float(np.mean([score["reward"] for score in scores])),
        "mean_format_reward": float(np.mean([score["format_reward"] for score in scores])),
        "mean_answer_reward": float(np.mean([score["answer_reward"] for score in scores])),
    }
    return (raw_rewards, metadata)


def compute_group_normalized_rewards_grpo(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute advantages by applying the requested baseline and normalization
    within each group.

    Args:
        raw_rewards: torch.Tensor
            shape (rollout_batch_size,). Unnormalized rewards for each rollout
            response, where rollout_batch_size = n_prompts_per_rollout_batch *
            group_size.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            For this problem, support mean, which subtracts the per-group mean
            reward. Later, none will mean no baseline subtraction.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            For this problem, support std, which divides by the per-group
            standard deviation. Later, none will mean no normalization and
            mean will mean divide by the per-group mean reward.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            advantages
                shape (rollout_batch_size,). Group-normalized rewards for each
                rollout response.
            metadata
                your choice of other statistics to log (e.g. mean, std, max/min
                of rewards).
    """
    # Reshape raw_rewards into groups
    num_groups = raw_rewards.shape[0] // group_size
    grouped_rewards = raw_rewards.view(num_groups, group_size)

    # Compute baseline if needed
    if baseline == "mean":
        baseline_values = grouped_rewards.mean(dim=1, keepdim=True)
        advantages = grouped_rewards - baseline_values
    elif baseline == "none":
        advantages = grouped_rewards.clone()
    else:
        raise NotImplementedError(f"Invalid baseline option: {baseline}. Only 'mean' and 'none' are supported.")

    # Normalize advantages if needed
    if advantage_normalizer == "std":
        std_dev = advantages.std(dim=1, keepdim=True, unbiased=(group_size > 1)) + advantage_eps
        normalized_advantages = advantages / std_dev
    elif advantage_normalizer == "mean":
        normalized_advantages = advantages / (grouped_rewards.mean(dim=1, keepdim=True) + advantage_eps)
    elif advantage_normalizer == "none":
        normalized_advantages = advantages.clone()
    else:
        raise NotImplementedError(f"Invalid advantage_normalizer option: {advantage_normalizer}. Only 'std', 'mean', and 'none' are supported.")

    # Flatten back to original shape
    flattened_advantages = normalized_advantages.view(-1)
    metadata = {
        "mean_advantage": flattened_advantages.mean().item(),
        "std_advantage": flattened_advantages.std(unbiased=(flattened_advantages.numel() > 1)).item(),
        "max_advantage": flattened_advantages.max().item(),
        "min_advantage": flattened_advantages.min().item(),
    }

    return flattened_advantages, metadata


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None, 
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy-gradient loss at every token, where
    raw_rewards_or_advantages is either the raw reward or an
    already-normalized advantage.

    Args:
        raw_rewards_or_advantages: torch.Tensor
            Shape (batch_size,) or (batch_size, 1), scalar reward/advantage for
            each rollout response.
        policy_log_probs: torch.Tensor
            Shape (batch_size, sequence_length), logprobs for each token.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style
            token-level reweighting and clipping; "gspo": do GSPO-style
            sequence-level reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        response_mask: torch.Tensor | None = None
            Optional shape (batch_size, sequence_length) mask over response
            tokens. Required for GSPO implementations that average the
            sequence-level log-ratio over response tokens only.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            per_token_policy_gradient_loss
                Shape (batch_size, sequence_length), the per-token
                policy-gradient loss (to be aggregated across the batch and
                sequence dimensions in the training loop).
            metadata
                Statistics from the underlying loss call, such as
                clip-fraction components.
    """
    if importance_reweighting_method != "none":
        assert old_log_probs is not None, "old_log_probs required if importance_reweighting_method is not `none`"
    
    if importance_reweighting_method in ('grpo', 'gspo'):
        assert cliprange is not None, "cliprange required if importance_reweighting_method is `grpo` or `gspo`"
    
    if importance_reweighting_method == "gspo":
        assert response_mask is not None, "response_mask required if importance_reweighting_method is `gspo`"

    advantages = raw_rewards_or_advantages.view(-1, 1)  # Shape (batch_size, 1)
    
    metadata = {}
    if importance_reweighting_method == "none":
        per_token_loss = -policy_log_probs * advantages  # Shape (batch_size, sequence_length)
    elif importance_reweighting_method == "noclip":
        importance_reweighting_terms = torch.exp(policy_log_probs - old_log_probs)
        per_token_loss = -importance_reweighting_terms * advantages
    elif importance_reweighting_method == "grpo":
        importance_reweighting_terms = torch.exp(policy_log_probs - old_log_probs)
        per_token_loss = torch.max(
            -importance_reweighting_terms * advantages,
            -torch.clamp(importance_reweighting_terms, min=1-cliprange, max=1+cliprange) * advantages,
        )
    elif importance_reweighting_method == "gspo":
        sequence_length = response_mask.sum(dim=1, keepdim=True).clamp(min=1)
        sequence_log_ratio = ((policy_log_probs - old_log_probs) * response_mask).sum(dim=1, keepdim=True) / sequence_length
        importance_reweighting_terms = torch.exp(sequence_log_ratio)
        per_token_loss = torch.max(
            -importance_reweighting_terms * advantages,
            -torch.clamp(importance_reweighting_terms, min=1-cliprange, max=1+cliprange) * advantages,
        ).expand_as(policy_log_probs)
    else:
        raise NotImplementedError("Importance reweighting method valid values: none | noclip | grpo | gspo")
    return per_token_loss, metadata
    

def aggregate_loss_across_microbatch_sequence(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Aggregate the per-token policy-gradient loss according to the response
    mask and loss-normalization strategy.

    Args:
        per_token_policy_gradient_loss: torch.Tensor
            Shape (batch_size, sequence_length), the per-token policy-gradient
            loss (to be aggregated across the batch and sequence dimensions in
            the training loop).
        mask
            torch.Tensor of shape (batch_size, sequence_length) denoting which
            positions should be included in the loss.
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant.
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        loss: torch.Tensor
            A scalar containing the average loss. Make sure you can later call
            backward on this loss.
    """
    if loss_normalization == "sequence":
        sequence_length = mask.sum(dim=1).clamp(min=1)  # Shape (batch_size,)
        sequence_loss = (per_token_policy_gradient_loss * mask).sum(dim=1) / sequence_length  # Shape (batch_size,)
        loss = sequence_loss.mean()  # Scalar
    elif loss_normalization == "constant":
        if normalization_constant is None:
            raise NotImplementedError("normalization_constant must be provided when loss_normalization is 'constant'.")
        loss = (per_token_policy_gradient_loss * mask).sum() / normalization_constant  # Scalar
    else:
        raise NotImplementedError(f"Invalid loss_normalization option: {loss_normalization}. Only 'sequence' and 'constant' are supported.")

    return loss


def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Execute forward-and-backward passes, with gradient_accumulation_steps
    microbatches.

    Args:
        model: PreTrainedModel
            HuggingFace model to train.
        tokenizer: PreTrainedTokenizer
            Tokenizer to use for tokenization.
        optimizer: Optimizer
            Optimizer for the model.
        gradient_accumulation_steps: int
            Number of microbatches per optimizer step.
        max_grad_norm: float | None
            If not None, clip the gradient norm to this value before calling
            optimizer.step().
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        repeated_prompts: list[str]
            The prompts for the examples. The length of this list is
            rollout_batch_size, because the prompt for each example is repeated
            group_size times.
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            If mean, subtract the per-group mean reward; if none, do nothing.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            If std, divide by the per-group standard deviation; if none, do
            nothing; if mean, divide by the per-group mean reward.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style token-level
            reweighting and clipping; "gspo": do GSPO-style sequence-level
            reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant (fixed
            for all of training).
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor | float]].
            loss
                scalar tensor. The batch loss, adjusted for gradient
                accumulation. We return this so we can log it.
            metadata
                Dict with metadata from the underlying loss call, gradient norm
                before clipping, and any other statistics you might want to log.
    """
    rewards, reward_metadata = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, advantage_metadata = compute_group_normalized_rewards_grpo(rewards, group_size, baseline, advantage_eps, advantage_normalizer)
    microbatch_size = len(repeated_prompts) // gradient_accumulation_steps
    microbatch_losses = []
    total_token_entropy = 0.0
    num_response_tokens = 0
    tokenized_results = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    
    for i in range(0, len(repeated_prompts), microbatch_size):
        microbatch_input_ids = tokenized_results["input_ids"][i:i + microbatch_size].to(model.device)
        microbatch_labels = tokenized_results["labels"][i:i + microbatch_size].to(model.device)
        microbatch_response_mask = tokenized_results["response_mask"][i:i + microbatch_size].to(model.device)
        microbatch_old_log_probs = (
            old_log_probs[i:i + microbatch_size].to(model.device)
            if old_log_probs is not None else None
        )

        # Compute log probabilities of the responses
        policy_log_probs = get_response_log_probs(
            model, 
            microbatch_input_ids, 
            microbatch_labels, 
            return_token_entropy=True
        )

        # Compute rewards and advantages
        microbatch_advantages = advantages[i:i + microbatch_size].to(model.device)

        # Compute per-token policy gradient loss
        per_token_loss, _ = compute_policy_gradient_loss(
            microbatch_advantages,
            policy_log_probs["log_probs"],
            importance_reweighting_method,
            microbatch_old_log_probs,
            cliprange,
            response_mask=microbatch_response_mask
        )

        # Aggregate loss across the microbatch
        loss = aggregate_loss_across_microbatch_sequence(
            per_token_loss, 
            mask=microbatch_response_mask, 
            loss_normalization=loss_normalization, 
            normalization_constant=normalization_constant
        )

        if loss_normalization == "sequence":
            loss = loss * microbatch_input_ids.shape[0] / len(repeated_prompts)  # Adjust for gradient accumulation
        # Backpropagation
        loss.backward()

        microbatch_losses.append(loss.item())
        total_token_entropy += policy_log_probs["token_entropy"].detach()[microbatch_response_mask].float().sum().item()
        num_response_tokens += microbatch_response_mask.sum().item()

    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
    else:
        grad_norm = torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm().item()
    optimizer.step()
    optimizer.zero_grad()

    batch_loss = sum(microbatch_losses)
    metadata = {
        **reward_metadata,
        **advantage_metadata,
        "loss": batch_loss,
        "grad_norm": grad_norm,  # Before clipping, over the accumulated batch gradient.
        "token_entropy": total_token_entropy / max(num_response_tokens, 1),
        "mean_response_length": num_response_tokens / len(rollout_responses),
    }
    return torch.tensor(batch_loss), metadata
