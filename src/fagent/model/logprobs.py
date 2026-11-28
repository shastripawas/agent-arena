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
    raise NotImplementedError("Phase 2: action_logprobs")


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
    raise NotImplementedError("Phase 2: transcript_logprobs")
