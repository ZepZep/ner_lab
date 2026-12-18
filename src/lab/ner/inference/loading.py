"""Loading a saved model: its weights, its tokenizer, the encoding it was trained under."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, PreTrainedTokenizerBase
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from lab.ner.models.registry import BUILTIN_ARCHITECTURES, Architecture, build_model
from lab.ner.training.trainer import read_model_encoding

MODEL_AUTO_CLASS = "AutoModelForTokenClassification"


def load_model(
    model_dir: str | Path,
    device: str = "auto",
    architecture: str | Architecture | None = None,
    use_remote_code: bool = False,
) -> tuple[torch.nn.Module, PreTrainedTokenizerBase, dict[str, Any]]:
    """
    Load a saved model, its tokenizer, and the `encoding.json` beside them.

    A model built from a builtin architecture loads as any transformers model does,
    from its `config.json` and weights, in float32. A CRF model runs on the network
    code installed with `lab`; `use_remote_code=True` runs the copy saved beside its
    weights instead — the code it was trained with, for a model an older `lab`
    trained. That runs Python shipped with the model, as transformers'
    `trust_remote_code` does, so only set it for a model you trust. Reading
    `encoding.json`, windowing and decoding spans stay this `lab`'s either way.

    A model from a custom architecture callable is rebuilt by that callable over the
    backbone `encoding.json` names, then its fine-tuned weights are loaded on top;
    `architecture` hands the callable back.
    """
    model_dir = Path(model_dir).resolve()
    description = read_model_encoding(model_dir)
    recorded = description["model"]
    architecture = recorded["architecture"] if architecture is None else architecture

    if architecture in BUILTIN_ARCHITECTURES:
        model = load_pretrained_model(model_dir, use_remote_code=use_remote_code)
    else:
        model = _load_custom_model(model_dir, description, architecture, use_remote_code)

    model.to(resolve_device(device))
    model.eval()

    return model, AutoTokenizer.from_pretrained(model_dir), description


def load_pretrained_model(model_dir: str | Path, use_remote_code: bool = False):
    """
    A saved transformers model, on the installed code or on the code saved beside it.

    The model class is the one `config.json` names. A model that carries no code of
    its own, such as the linear one, runs on the installed transformers either way, so
    an ensemble can mix it with CRF members under one `use_remote_code`. A folder with
    no `config.json` is a CRF or multihead model an older `lab` saved, and raises saying
    so.
    """
    config_path = Path(model_dir) / "config.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"{model_dir} has no config.json: it is a CRF or multihead model saved by a lab "
            "older than D175, which kept only bare weights. Load it with the lab version that "
            "trained it, or convert it to the current format, which needs no retraining."
        )

    auto_map = json.loads(config_path.read_text(encoding="utf-8")).get("auto_map", {})

    if not use_remote_code or MODEL_AUTO_CLASS not in auto_map:
        return AutoModelForTokenClassification.from_pretrained(model_dir, dtype=torch.float32)

    config_class = get_class_from_dynamic_module(auto_map["AutoConfig"], str(model_dir))
    model_class = get_class_from_dynamic_module(auto_map[MODEL_AUTO_CLASS], str(model_dir))

    return model_class.from_pretrained(
        model_dir, config=config_class.from_pretrained(model_dir), dtype=torch.float32
    )


def _load_custom_model(
    model_dir: Path,
    description: dict[str, Any],
    architecture: str | Architecture,
    use_remote_code: bool,
):
    if use_remote_code:
        raise ValueError(
            "use_remote_code runs the network code a builtin architecture saves beside its "
            f"weights; {model_dir} was built by a custom architecture, which `architecture` "
            "rebuilds instead."
        )

    label2id = description["encoding"]["label2id"]
    recorded = description["model"]
    model = build_model(
        base_model=recorded["base_model"],
        label2id=label2id,
        id2label={int(index): label for label, index in label2id.items()},
        architecture=architecture,
        **recorded.get("architecture_kwargs", {}),
    )
    model.load_state_dict(load_state_dict(model_dir))

    return model


def load_state_dict(model_dir: str | Path) -> dict[str, Any]:
    """Read the weights the Trainer wrote for a model it could not `save_pretrained`."""
    model_dir = Path(model_dir)
    safetensors_path = model_dir / "model.safetensors"
    binary_path = model_dir / "pytorch_model.bin"

    if safetensors_path.exists():
        from safetensors.torch import load_file

        return load_file(str(safetensors_path))

    if binary_path.exists():
        return torch.load(binary_path, map_location="cpu", weights_only=True)

    raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin in {model_dir}.")


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve `"auto"` against what this machine actually has."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' was requested but CUDA is not available.")

    return torch.device(device)
