"""Helpers of the verifier trainer: seeding, config loading, RNG state and checkpoint resolution."""

import glob
import os
import random
from typing import Dict, Optional

import numpy as np
import torch
import yaml

from grv_sam3.paths import REPO_ROOT
from grv_sam3.verify.train_data import resolve_config_path


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def passthrough_collate(batch):
    if len(batch) != 1:
        raise ValueError("Expected batch_size=1 for passthrough_collate.")
    return batch[0]


def is_oom_error(err: RuntimeError) -> bool:
    msg = str(err).lower()
    return "out of memory" in msg or "cuda oom" in msg


def capture_rng_state() -> Dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    else:
        state["torch_cuda"] = None
    return state


def restore_rng_state(state: Dict):
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def move_optimizer_state_to_param_device(optimizer: torch.optim.Optimizer):
    # optimizer.load_state_dict loads tensors to CPU; move them back to each param device.
    for param, state in optimizer.state.items():
        if param is None:
            continue
        device = param.device
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    candidates = []
    for path in glob.glob(os.path.join(output_dir, "checkpoint_*")):
        if not os.path.isdir(path):
            continue
        if not os.path.exists(os.path.join(path, "training_state.pt")):
            continue
        name = os.path.basename(path)
        try:
            step = int(name.split("checkpoint_")[-1])
        except ValueError:
            continue
        candidates.append((step, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def resolve_resume_dir(args, train_cfg: Dict, output_dir: str) -> Optional[str]:
    train_section = train_cfg.get("train", {})
    resume_from = args.resume_from or train_section.get("resume_from")
    auto_resume = bool(train_section.get("auto_resume", False))
    if args.auto_resume:
        auto_resume = True

    if resume_from:
        resume_dir = os.path.abspath(resume_from)
        if not os.path.isdir(resume_dir):
            raise FileNotFoundError(f"resume_from is not a directory: {resume_dir}")
        return resume_dir

    if auto_resume:
        latest = find_latest_checkpoint(output_dir)
        if latest is not None:
            return latest
    return None


def resolve_init_adapter_dir(
    args,
    model_cfg: Dict,
    config_dir: str,
) -> Optional[str]:
    init_from = args.init_adapter_from or model_cfg.get("init_adapter_path")
    if not init_from:
        return None

    init_dir = resolve_config_path(
        str(init_from),
        config_dir=config_dir,
        repo_root=str(REPO_ROOT),
    )
    if not os.path.isdir(init_dir):
        raise FileNotFoundError(f"init adapter directory not found: {init_dir}")
    config_path = os.path.join(init_dir, "adapter_config.json")
    weight_paths = (
        os.path.join(init_dir, "adapter_model.safetensors"),
        os.path.join(init_dir, "adapter_model.bin"),
    )
    if not os.path.isfile(config_path) or not any(os.path.isfile(path) for path in weight_paths):
        raise FileNotFoundError(
            f"init adapter directory is incomplete: {init_dir}; expected adapter_config.json "
            "and adapter_model.safetensors or adapter_model.bin"
        )
    return init_dir
