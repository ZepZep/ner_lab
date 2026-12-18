"""Building a multihead model to train, over a pretrained encoder."""

from __future__ import annotations

from lab.ner.models.lab_ner import (
    LabNerMultiHeadConfig,
    LabNerMultiHeadCRFConfig,
    LabNerMultiHeadCRFForTokenClassification,
    LabNerMultiHeadForTokenClassification,
)
from lab.ner.models.registry import load_backbone

HEAD_ID2LABEL = {0: "O", 1: "B", 2: "I"}


def build_multihead_model(
    base_model: str, entity_labels: list[str], dropout: float = 0.1
) -> LabNerMultiHeadForTokenClassification:
    """
    A pretrained encoder with one O/B/I head per entity type in `entity_labels`, to train.

    The model is built from its configuration, then the pretrained encoder at
    `base_model` takes the place of the randomly initialised one, in float32, as
    `build_crf_model` does.
    """
    backbone = load_backbone(base_model)
    config = LabNerMultiHeadConfig(
        backbone_config=backbone.config,
        entity_labels=list(entity_labels),
        id2label=HEAD_ID2LABEL,
        classifier_dropout=dropout,
    )
    model = LabNerMultiHeadForTokenClassification(config)
    model.backbone = backbone

    return model


def build_multihead_crf_model(
    base_model: str,
    entity_labels: list[str],
    dropout: float = 0.1,
    constrain_transitions: bool = True,
) -> LabNerMultiHeadCRFForTokenClassification:
    """The `build_multihead_model` counterpart with a CRF chain per head."""
    backbone = load_backbone(base_model)
    config = LabNerMultiHeadCRFConfig(
        backbone_config=backbone.config,
        entity_labels=list(entity_labels),
        id2label=HEAD_ID2LABEL,
        classifier_dropout=dropout,
        constrain_transitions=constrain_transitions,
    )
    model = LabNerMultiHeadCRFForTokenClassification(config)
    model.backbone = backbone

    return model


MODEL_BUILDERS = {"multihead": build_multihead_model, "multihead_crf": build_multihead_crf_model}
