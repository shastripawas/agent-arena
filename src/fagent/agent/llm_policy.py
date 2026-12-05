"""The language-model policy: prompt messages in, sampled text plus token log-probs out.

It plugs into the same runner as RandomPolicy and WalkthroughPolicy (Policy interface),
and additionally records what training needs: the generated token ids and their
log-probabilities at sampling time.
"""

from __future__ import annotations

import torch  # noqa: F401
from torch import nn

from fagent.agent.policies import Policy, PolicyOutput
from fagent.envs.textworld_env import StepResult
from fagent.utils.config import ModelConfig


class LLMPolicy(Policy):
    """Samples one reply per turn from a (LoRA-wrapped) causal language model."""

    name = "llm"

    def __init__(self, model: nn.Module, tokenizer, cfg: ModelConfig) -> None:
        """Contract
        - Keeps the model, tokenizer and settings; seeds torch's random generator with
          cfg.seed so a run is repeatable.
        - Does not change the model (no training mode, no new parameters).

        Tests: T2.3, T2.5
        Stuck? Ask the mentor: "stuck LLMPolicy". Resources: HF-CHAT
        """
        # MENTOR-WRITTEN (understanding mode)
        self.model = model  # a reference only: the model is not modified here
        self.tokenizer = tokenizer
        self.cfg = cfg
        torch.manual_seed(cfg.seed)

    def encode_prompt(self, messages: list[dict[str, str]]) -> torch.Tensor:
        """Turn chat messages into the exact token ids the model is given.

        Contract
        - Applies the tokenizer's chat template, with the generation prompt added (the
          template's "assistant turn starts here" marker) and thinking mode per
          cfg.enable_thinking where the template supports it.
        - Returns a 1-D LongTensor. Same messages give the same ids.

        Tests: T2.3
        Stuck? Ask the mentor: "stuck encode_prompt". Resources: HF-CHAT, UNSLOTH-QWEN35
        """
        # MENTOR-WRITTEN (understanding mode)
        # The chat template wraps each message in the model's role markers; add_generation_prompt
        # appends "<|im_start|>assistant" so the model starts the assistant turn. enable_thinking
        # is a template option (Qwen's template uses it; templates without it ignore it).
        ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=self.cfg.enable_thinking,
            tokenize=True,
            return_dict=False,
        )
        return torch.tensor(ids, dtype=torch.long)

    def act(self, messages: list[dict[str, str]], step: StepResult) -> PolicyOutput:
        """Sample one reply.

        Contract
        - Samples with cfg.temperature and cfg.top_p, at most cfg.max_new_tokens new tokens,
          with gradients off.
        - token_ids: the generated tokens only (no prompt tokens, no padding); includes the
          end-of-sequence token if one was generated.
        - logprobs: one float per token in token_ids, the log-probability of that token
          under the model's own distribution at that step (with temperature 1 and top_p 1
          this is exactly the sampling distribution). Must match action_logprobs (T2.3).
        - text: the decoded token_ids with special tokens removed.

        Edge cases to handle
        - The model stops early (end-of-sequence before the cap).
        - The model never stops (the cap is reached; text may then lack a COMMAND: line,
          which the runner records as invalid).

        Tests: T2.3, T2.5, test_llm_policy_output_consistent
        Stuck? Ask the mentor: "stuck LLMPolicy.act". Resources: HF-GEN-SCORES, HF-CHAT
        """
        # MENTOR-WRITTEN (understanding mode)
        device = next(self.model.parameters()).device
        prompt = self.encode_prompt(messages).to(device).unsqueeze(0)  # [1, P]
        with torch.no_grad():  # sampling only; training re-scores with gradients via action_logprobs
            out = self.model.generate(
                prompt,
                attention_mask=torch.ones_like(prompt),
                do_sample=True,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                top_k=0,  # disable HF's default top-k so we sample from the full distribution
                max_new_tokens=self.cfg.max_new_tokens,
                output_logits=True,  # RAW logits per step (not the filtered/renormalised scores)
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        # generate returns prompt + reply: keep the reply only (includes <eos> if one was produced)
        new_ids = out.sequences[0, prompt.shape[1]:].tolist()
        logprobs: list[float] = []
        for tok, step_logits in zip(new_ids, out.logits):  # one [1, V] tensor per generated token
            logprobs.append(float(torch.log_softmax(step_logits[0].float(), dim=-1)[tok]))
        token_ids = new_ids[: len(logprobs)]
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return PolicyOutput(text=text, token_ids=token_ids, logprobs=logprobs)
