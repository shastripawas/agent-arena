"""Load YAML configs from `configs/` into typed, frozen dataclasses.

Plumbing (mentor-written): it only parses and type-checks files. Rules about what the
values mean (for example, that split ranges must not overlap) live in the modules that use them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SPLITS: tuple[str, ...] = ("train", "val", "test")


def config_dir() -> Path:
    """Return the configs directory: $FAGENT_CONFIG_DIR if set, else `<repo>/configs`."""
    env = os.environ.get("FAGENT_CONFIG_DIR")
    if env:
        return Path(env)
    # src/fagent/utils/config.py -> parents[3] is the repository root
    return Path(__file__).resolve().parents[3] / "configs"


@dataclass(frozen=True)
class SeedRange:
    """A block of consecutive game seeds: `count` seeds, the first one being `start`."""

    start: int
    count: int


@dataclass(frozen=True)
class LevelConfig:
    """One difficulty level, as written in `configs/games/level_N.yaml`."""

    level: int
    world_size: int  # number of rooms (tw-make --world-size)
    nb_objects: int  # minimum number of objects (tw-make --nb-objects)
    quest_length: int  # actions the quest needs (tw-make --quest-length)
    max_episode_steps: int  # turn cap per episode
    splits: dict[str, SeedRange]  # keys: exactly SPLITS
    # Seeds with no usable game: tw-make cannot build it, or its walkthrough fails (found by
    # scripts/make_games.py or scripts/find_seeds.py). They stay part of their split's range but
    # must never be built, played, trained on or evaluated.
    exclude_seeds: frozenset[int] = frozenset()
    # tw-make --only-last-action: the goal text names only the quest's final action instead of
    # spelling out every step (the full text gives the walkthrough away; DECISIONS.md 2026-12-05).
    only_last_action: bool = False
    # tw-make --quest-breadth: number of subquests, each worth a point. None: not passed (tw-make's default).
    quest_breadth: int | None = None


def _require_int(d: dict[str, Any], key: str, where: str, minimum: int) -> int:
    if key not in d:
        raise ValueError(f"{where}: missing key '{key}'")
    value = d[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}: '{key}' must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{where}: '{key}' must be >= {minimum}, got {value}")
    return value


def level_from_dict(d: dict[str, Any], where: str = "level config") -> LevelConfig:
    """Build a LevelConfig from a parsed YAML mapping, checking keys and types."""
    if not isinstance(d, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(d).__name__}")
    raw_splits = d.get("splits")
    if not isinstance(raw_splits, dict) or set(raw_splits) != set(SPLITS):
        raise ValueError(f"{where}: 'splits' must have exactly the keys {SPLITS}")
    splits = {
        name: SeedRange(
            start=_require_int(raw_splits[name], "start", f"{where} splits.{name}", 0),
            count=_require_int(raw_splits[name], "count", f"{where} splits.{name}", 1),
        )
        for name in SPLITS
    }
    raw_exclude = d.get("exclude_seeds") or []
    if not isinstance(raw_exclude, list) or not all(
        isinstance(s, int) and not isinstance(s, bool) for s in raw_exclude
    ):
        raise TypeError(f"{where}: 'exclude_seeds' must be a list of ints")
    only_last_action = d.get("only_last_action", False)
    if not isinstance(only_last_action, bool):
        raise TypeError(f"{where}: 'only_last_action' must be true or false")
    return LevelConfig(
        level=_require_int(d, "level", where, 1),
        world_size=_require_int(d, "world_size", where, 0),
        nb_objects=_require_int(d, "nb_objects", where, 0),
        quest_length=_require_int(d, "quest_length", where, 1),
        max_episode_steps=_require_int(d, "max_episode_steps", where, 1),
        splits=splits,
        exclude_seeds=frozenset(raw_exclude),
        only_last_action=only_last_action,
        quest_breadth=_require_int(d, "quest_breadth", where, 1) if "quest_breadth" in d else None,
    )


def load_level(level: int, root: Path | None = None) -> LevelConfig:
    """Load `configs/games/level_<level>.yaml`."""
    path = (root or config_dir()) / "games" / f"level_{level}.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = level_from_dict(yaml.safe_load(f), where=str(path))
    if cfg.level != level:
        raise ValueError(f"{path}: file says level {cfg.level}, expected {level}")
    return cfg


def list_levels(root: Path | None = None) -> list[int]:
    """Level numbers for which `configs/games/level_N.yaml` exists, ascending."""
    games = (root or config_dir()) / "games"
    levels = []
    for p in games.glob("level_*.yaml"):
        suffix = p.stem.removeprefix("level_")
        if suffix.isdigit():
            levels.append(int(suffix))
    return sorted(levels)


@dataclass(frozen=True)
class PromptConfig:
    """Prompt settings, as written in `configs/prompt.yaml`."""

    system: str  # fixed instructions
    output_format: str  # how the reply must end (the COMMAND: line)
    show_admissible: bool  # list the currently valid commands in the prompt
    history_budget: int  # max size of the rendered history (units of the count_tokens function)
    invalid_feedback: str  # observation shown after an output with no command
    invalid_command_label: str  # stands in for the command in history after such an output
    # Phase 3 (DECISIONS.md 2026-12-06): strip banner/status line before text enters the prompt.
    clean_observations: bool = False
    admissible_header: str = "Valid commands:"  # heading of the valid-commands section


@dataclass(frozen=True)
class RewardConfig:
    """Reward constants, as written in `configs/reward.yaml` (frozen after Phase 3)."""

    invalid_penalty: float  # c: subtracted on an invalid turn
    penalise_offlist: bool  # also count commands outside the admissible list as invalid


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation settings, as written in `configs/eval.yaml`."""

    bootstrap_samples: int
    alpha: float
    bootstrap_seed: int
    random_policy_seed: int


def _require_str(d: dict[str, Any], key: str, where: str) -> str:
    if not isinstance(d.get(key), str):
        raise TypeError(f"{where}: '{key}' must be a string")
    return d[key]


def _require_bool(d: dict[str, Any], key: str, where: str) -> bool:
    if not isinstance(d.get(key), bool):
        raise TypeError(f"{where}: '{key}' must be true or false")
    return d[key]


def load_prompt(root: Path | None = None) -> PromptConfig:
    """Load `configs/prompt.yaml`."""
    path = (root or config_dir()) / "prompt.yaml"
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    w = str(path)
    return PromptConfig(
        system=_require_str(d, "system", w).strip(),
        output_format=_require_str(d, "output_format", w).strip(),
        show_admissible=_require_bool(d, "show_admissible", w),
        history_budget=_require_int(d, "history_budget", w, 0),
        invalid_feedback=_require_str(d, "invalid_feedback", w).strip(),
        invalid_command_label=_require_str(d, "invalid_command_label", w).strip(),
        clean_observations=_require_bool(d, "clean_observations", w) if "clean_observations" in d else False,
        admissible_header=_require_str(d, "admissible_header", w).strip() if "admissible_header" in d else "Valid commands:",
    )


def load_reward(root: Path | None = None) -> RewardConfig:
    """Load `configs/reward.yaml`."""
    path = (root or config_dir()) / "reward.yaml"
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    w = str(path)
    c = d.get("invalid_penalty")
    if isinstance(c, bool) or not isinstance(c, (int, float)) or c < 0:
        raise ValueError(f"{w}: 'invalid_penalty' must be a number >= 0")
    return RewardConfig(invalid_penalty=float(c), penalise_offlist=_require_bool(d, "penalise_offlist", w))


def load_eval(root: Path | None = None) -> EvalConfig:
    """Load `configs/eval.yaml`."""
    path = (root or config_dir()) / "eval.yaml"
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    w = str(path)
    alpha = d.get("alpha")
    if not isinstance(alpha, float) or not 0.0 < alpha < 1.0:
        raise ValueError(f"{w}: 'alpha' must be a float in (0, 1)")
    return EvalConfig(
        bootstrap_samples=_require_int(d, "bootstrap_samples", w, 1),
        alpha=alpha,
        bootstrap_seed=_require_int(d, "bootstrap_seed", w, 0),
        random_policy_seed=_require_int(d, "random_policy_seed", w, 0),
    )


@dataclass(frozen=True)
class ModelConfig:
    """Model, LoRA and sampling settings, as written in `configs/model.yaml`."""

    model_id: str  # Hub id or local directory
    dtype: str  # "bfloat16" | "float16" | "float32"
    load_in_4bit: bool
    device: str  # "auto" | "cuda" | "cpu"
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_targets: tuple[str, ...] | str | None  # module-name suffixes, "all-linear", or None (unset)
    temperature: float
    top_p: float
    max_new_tokens: int
    enable_thinking: bool
    group_size: int
    seed: int


DTYPES = ("bfloat16", "float16", "float32")


def model_from_dict(d: dict[str, Any], where: str = "model config") -> ModelConfig:
    """Build a ModelConfig from a parsed YAML mapping, checking keys and types."""
    dtype = _require_str(d, "dtype", where)
    if dtype not in DTYPES:
        raise ValueError(f"{where}: dtype must be one of {DTYPES}, got {dtype!r}")
    device = _require_str(d, "device", where)
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"{where}: device must be auto, cuda or cpu")
    targets = d.get("lora_targets")
    if isinstance(targets, list):
        if not targets or not all(isinstance(x, str) and x for x in targets):
            raise TypeError(f"{where}: lora_targets must be a non-empty list of strings")
        targets = tuple(targets)
    elif not (targets is None or targets == "all-linear"):
        raise TypeError(f"{where}: lora_targets must be a list of names, \"all-linear\", or null")
    floats = {}
    for key, lo, hi in (("lora_dropout", 0.0, 1.0), ("temperature", 0.0, 10.0), ("top_p", 0.0, 1.0)):
        v = d.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"{where}: '{key}' must be a number in [{lo}, {hi}]")
        floats[key] = float(v)
    return ModelConfig(
        model_id=_require_str(d, "model_id", where),
        dtype=dtype,
        load_in_4bit=_require_bool(d, "load_in_4bit", where),
        device=device,
        lora_r=_require_int(d, "lora_r", where, 1),
        lora_alpha=_require_int(d, "lora_alpha", where, 1),
        lora_targets=targets,
        max_new_tokens=_require_int(d, "max_new_tokens", where, 1),
        enable_thinking=_require_bool(d, "enable_thinking", where),
        group_size=_require_int(d, "group_size", where, 1),
        seed=_require_int(d, "seed", where, 0),
        **floats,
    )


def load_model_config(root: Path | None = None) -> ModelConfig:
    """Load `configs/model.yaml`."""
    path = (root or config_dir()) / "model.yaml"
    with open(path, encoding="utf-8") as f:
        return model_from_dict(yaml.safe_load(f), where=str(path))


@dataclass(frozen=True)
class TrainConfig:
    """GRPO training settings (`configs/train_grpo.yaml`)."""

    games_per_step: int
    group_size: int
    max_turns: int
    max_new_tokens: int
    gen_batch: int
    micro_batch_tokens: int
    minibatches: int
    epochs: int
    clip_eps: float
    std_floor: float
    lr: float
    weight_decay: float
    max_grad_norm: float
    total_batches: int
    val_every: int
    val_games: int
    checkpoint_every: int
    checkpoint_minutes: float
    seed: int
    # Phase 5. "episode": option A, one advantage per episode. "turn": option C, one per turn.
    # The other three only matter in "turn" mode (see train.advantages.turn_advantages).
    advantage_mode: str = "episode"
    gamma: float = 1.0
    leave_one_out: bool = False
    min_alive: int = 4


def train_from_dict(d: dict[str, Any], where: str = "train config") -> TrainConfig:
    """Build a TrainConfig from a parsed YAML mapping, checking keys, types and ranges."""
    ints = {
        k: _require_int(d, k, where, lo)
        for k, lo in (
            ("games_per_step", 1), ("group_size", 1), ("max_turns", 1), ("max_new_tokens", 1),
            ("gen_batch", 1), ("micro_batch_tokens", 1), ("minibatches", 1), ("epochs", 1),
            ("total_batches", 1), ("val_every", 1), ("val_games", 1), ("checkpoint_every", 1), ("seed", 0),
        )
    }
    floats = {}
    for key, lo, hi, open_lo in (
        ("clip_eps", 0.0, 1.0, True), ("std_floor", 0.0, 10.0, True), ("lr", 0.0, 1.0, True),
        ("weight_decay", 0.0, 1.0, False), ("max_grad_norm", 0.0, 1e6, True), ("checkpoint_minutes", 0.0, 1e6, True),
    ):
        v = d.get(key)
        ok = not isinstance(v, bool) and isinstance(v, (int, float)) and (lo < v if open_lo else lo <= v) and v <= hi
        if not ok:
            raise ValueError(f"{where}: '{key}' must be a number in {'(' if open_lo else '['}{lo}, {hi}]")
        floats[key] = float(v)
    if ints["games_per_step"] % ints["minibatches"]:
        raise ValueError(f"{where}: games_per_step must be divisible by minibatches (whole groups per minibatch)")
    mode = d.get("advantage_mode", "episode")
    if mode not in ("episode", "turn"):
        raise ValueError(f"{where}: 'advantage_mode' must be 'episode' or 'turn', got {mode!r}")
    gamma = d.get("gamma", 1.0)
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not 0.0 <= gamma <= 1.0:
        raise ValueError(f"{where}: 'gamma' must be a number in [0, 1]")
    loo = d.get("leave_one_out", False)
    if not isinstance(loo, bool):
        raise TypeError(f"{where}: 'leave_one_out' must be true or false")
    alive = _require_int(d, "min_alive", where, 1) if "min_alive" in d else 4
    return TrainConfig(**ints, **floats, advantage_mode=mode, gamma=float(gamma), leave_one_out=loo, min_alive=alive)


def load_train(root: Path | None = None) -> TrainConfig:
    """Load `configs/train_grpo.yaml`."""
    path = (root or config_dir()) / "train_grpo.yaml"
    with open(path, encoding="utf-8") as f:
        return train_from_dict(yaml.safe_load(f), where=str(path))
