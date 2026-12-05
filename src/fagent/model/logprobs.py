"""Score actions under the current model: log-probability of each action token.

Training (Phases 4 and 5) multiplies these by advantages, so they must equal the
log-probabilities the policy actually sampled with (T2.3). Everything later depends on it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: F401
from torch import nn


def action_logprobs(model: nn.Module, prompt_ids: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
    """Log-probability of each action token given the prompt and the earlier action tokens.

    Contract
    - prompt_ids: 1-D LongTensor of length P >= 1. action_ids: 1-D LongTensor of length L >= 1.
    - Returns a 1-D float tensor of length L: element i is log p(action_ids[i] | prompt_ids,
      action_ids[:i]) under the model as it is now (teacher forcing).
    - Differentiable: if the model has trainable parameters, gradients flow back to them.
    - Prompt tokens get no score of their own; only action tokens are returned.
    - Matches the log-probabilities captured at sampling time (temperature 1, top_p 1)
      within 1e-3 per token.

    Edge cases to handle
    - L == 1.
    - Inputs on a different device from the model.

    Tests: T2.3, test_action_logprobs_shape_and_grad, test_action_logprobs_causal
    Stuck? Ask the mentor: "stuck action_logprobs". Resources: HF-GEN-SCORES, HF-LOGPROB-FORUM, GUIDE-TECH
    """

    # MENTOR-WRITTEN (override 2026-12-05): human's structure kept; lines marked "corrected by mentor" changed.

    # Move inputs to the model's device (edge case: inputs on another device)  # corrected by mentor
    device = next(model.parameters()).device  # corrected by mentor
    prompt_ids = prompt_ids.to(device)  # corrected by mentor
    action_ids = action_ids.to(device)  # corrected by mentor

    # Concatenate prompt and generated output
    input_ids = torch.cat([prompt_ids, action_ids])

    # No torch.no_grad(): the result must stay differentiable; the caller decides.  # corrected by mentor
    outputs = model(input_ids.unsqueeze(0))  # [P+L] -> [1, P+L]: the model needs a batch dim  # corrected by mentor

    logits = outputs.logits

    # Extract logits corresponding to output tokens
    prompt_len = len(prompt_ids)

    output_logits = logits[0, prompt_len - 1:-1, :]  # drop the batch dim: [L, V]  # corrected by mentor

    # Convert logits into log probabilities (in float32: bf16 is too coarse over a 248k vocab)
    log_probs = F.log_softmax(output_logits.float(), dim=-1)  # corrected by mentor

    # Gather log probability of each actual output token: [L, V] with index [L, 1] -> [L]
    token_log_probs = log_probs.gather(
        dim=-1,
        index=action_ids.unsqueeze(-1)
    ).squeeze(-1)

    return token_log_probs

    #raise NotImplementedError("Phase 2: action_logprobs")


def transcript_logprobs(
    model: nn.Module, full_ids: torch.Tensor, action_spans: list[tuple[int, int]]
) -> list[torch.Tensor]:
    """Per-turn action log-probabilities from ONE forward pass over a whole transcript.

    Contract
    - full_ids: 1-D LongTensor holding the whole transcript. Each span (start, end) marks the
      action tokens full_ids[start:end] of one turn; spans are in order, do not overlap, and
      start >= 1.
    - Returns one tensor per span, equal (within 1e-4 in float32) to
      action_logprobs(model, full_ids[:start], full_ids[start:end]).
    - Exactly one forward pass of the model.

    Edge cases to handle
    - A span at the very end of the transcript.
    - Adjacent spans (end of one == start of the next).
    - Invalid spans (start < 1, end > len, start >= end, overlapping) -> ValueError.

    Tests: T2.4
    Stuck? Ask the mentor: "stuck transcript_logprobs". Resources: GUIDE-TECH
    """
    # MENTOR-WRITTEN (understanding mode)
    # Validate spans first: in order, non-overlapping, non-empty, inside the transcript, start >= 1.
    n = len(full_ids)
    prev_end = 0
    for start, end in action_spans:
        if start < 1:
            raise ValueError(f"span {(start, end)}: start must be >= 1 (no row predicts token 0)")
        if end > n:
            raise ValueError(f"span {(start, end)}: end is past the transcript length {n}")
        if start >= end:
            raise ValueError(f"span {(start, end)}: empty span")
        if start < prev_end:
            raise ValueError(f"span {(start, end)}: overlaps or precedes the previous span")
        prev_end = end

    device = next(model.parameters()).device
    ids = full_ids.to(device)
    # ONE forward pass. Causal mask: row k depends on tokens 0..k only, so these rows equal
    # those of a separate pass that stops at each span's start.
    logits = model(ids.unsqueeze(0)).logits[0]  # [N, V]

    out = []
    for start, end in action_spans:
        # token j is predicted by row j-1, so the span uses rows start-1 .. end-2
        span_logp = F.log_softmax(logits[start - 1 : end - 1].float(), dim=-1)  # [end-start, V]
        out.append(span_logp.gather(-1, ids[start:end].unsqueeze(-1)).squeeze(-1))
    return out

    #raise NotImplementedError("Phase 2: transcript_logprobs")
