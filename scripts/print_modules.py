"""Print the model's module names and types, to choose LoRA targets (BUILD_PLAN Phase 2, step 1).

Usage
    python scripts/print_modules.py                    # model from configs/model.yaml
    python scripts/print_modules.py --model-id <id>    # any Hub id or local folder
    python scripts/print_modules.py --linear-only      # only nn.Linear layers, grouped by name suffix

Loads on the "meta" device (no weights downloaded into memory) where possible, so it runs on
any machine. Plumbing (mentor-written): it only inspects; choosing the targets is yours.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter


def main(argv: list[str] | None = None) -> int:
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    from fagent.utils.config import load_model_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default=None)
    p.add_argument("--linear-only", action="store_true")
    args = p.parse_args(argv)

    model_id = args.model_id or load_model_config().model_id
    config = AutoConfig.from_pretrained(model_id)
    print(f"{model_id}: architectures={getattr(config, 'architectures', None)} model_type={config.model_type}")
    with init_empty_weights():  # structure only, no memory for weights
        model = AutoModelForCausalLM.from_config(config)

    if not args.linear_only:
        for name, module in model.named_modules():
            if name:
                print(f"{name:70s} {type(module).__name__}")
        print("I returned")
        #return 0

    suffixes: Counter[str] = Counter()
    shapes: dict[str, set[tuple[int, int]]] = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            suffix = name.rsplit(".", 1)[-1]
            suffixes[suffix] += 1
            shapes.setdefault(suffix, set()).add((module.in_features, module.out_features))
    print(f"\n{'suffix':24s} {'count':>6s}  in -> out")
    for suffix, n in suffixes.most_common():
        dims = ", ".join(f"{i}->{o}" for i, o in sorted(shapes[suffix]))
        print(f"{suffix:24s} {n:6d}  {dims}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
