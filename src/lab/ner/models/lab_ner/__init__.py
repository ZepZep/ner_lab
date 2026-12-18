"""
The lab_ner models: the network code a saved model carries with it.

Every module here imports only the standard library, torch, transformers and its
neighbours, relatively, because a saved model ships copies of them and is loaded where
`lab` is not installed. Importing the package registers each model with transformers'
Auto classes, so `AutoModelForTokenClassification.from_pretrained` loads a saved model
with this code, and saving one copies this code beside its weights.
"""

from transformers import AutoConfig, AutoModelForTokenClassification

from .configuration_lab_ner import (
    LabNerCRFConfig,
    LabNerMultiHeadConfig,
    LabNerMultiHeadCRFConfig,
)
from .modeling_crf import LabNerCRFForTokenClassification
from .modeling_multihead import LabNerMultiHeadForTokenClassification, head_balanced_loss
from .modeling_multihead_crf import LabNerMultiHeadCRFForTokenClassification

MODELS = (
    (LabNerCRFConfig, LabNerCRFForTokenClassification),
    (LabNerMultiHeadConfig, LabNerMultiHeadForTokenClassification),
    (LabNerMultiHeadCRFConfig, LabNerMultiHeadCRFForTokenClassification),
)

for config_class, model_class in MODELS:
    AutoConfig.register(config_class.model_type, config_class, exist_ok=True)
    AutoModelForTokenClassification.register(config_class, model_class, exist_ok=True)
    config_class.register_for_auto_class()
    model_class.register_for_auto_class("AutoModelForTokenClassification")

__all__ = [
    "LabNerCRFConfig",
    "LabNerCRFForTokenClassification",
    "LabNerMultiHeadCRFConfig",
    "LabNerMultiHeadCRFForTokenClassification",
    "LabNerMultiHeadConfig",
    "LabNerMultiHeadForTokenClassification",
    "head_balanced_loss",
]
