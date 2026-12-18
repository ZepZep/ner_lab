"""The configurations of the lab_ner token-classification models."""

from __future__ import annotations

from transformers import AutoConfig, PreTrainedConfig


class LabNerConfig(PreTrainedConfig):
    """
    What every lab_ner model is built from: a pretrained encoder and a head over it.

    `backbone_config` is the encoder's own configuration, nested whole, so a saved
    model rebuilds without the checkpoint it was trained from; given as a dictionary,
    as `config.json` stores it, it is read back into that encoder's configuration class.
    `classifier_dropout` is the dropout applied to the encoder's output before the head.
    Each architecture's configuration adds its own settings and its `model_type`.
    """

    sub_configs = {"backbone_config": AutoConfig}

    backbone_config: dict | PreTrainedConfig | None = None
    classifier_dropout: float = 0.1

    def __post_init__(self, **kwargs) -> None:
        if isinstance(self.backbone_config, dict):
            settings = dict(self.backbone_config)
            self.backbone_config = AutoConfig.for_model(settings.pop("model_type"), **settings)

        super().__post_init__(**kwargs)


class LabNerCRFConfig(LabNerConfig):
    """
    A CRF over one tag set: the labels in `label2id` and `id2label`, as for any classifier.

    `constrain_transitions` excludes the BIO transitions no well-formed tag sequence
    takes.
    """

    model_type = "lab_ner_crf"

    constrain_transitions: bool = True


class LabNerMultiHeadConfig(LabNerConfig):
    """
    One O/B/I head per entity type, `entity_labels` naming the types in head order.

    Each head's three tags are `id2label`'s, `O`, `B` and `I`, so a token can be inside
    entities of several types at once.
    """

    model_type = "lab_ner_multihead"

    entity_labels: list[str] | None = None


class LabNerMultiHeadCRFConfig(LabNerMultiHeadConfig):
    """
    The multihead model with a CRF chain per head.

    `constrain_transitions` excludes, in every head's chain, the BIO transitions no
    well-formed tag sequence takes.
    """

    model_type = "lab_ner_multihead_crf"

    constrain_transitions: bool = True
