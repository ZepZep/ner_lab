"""A Transformer shared by one O/B/I classification head per entity type."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers.modeling_outputs import TokenClassifierOutput

from .configuration_lab_ner import LabNerMultiHeadConfig
from .modeling_lab_ner import LabNerPreTrainedModel
from .packing import IGNORE_INDEX

BIO_CLASSES = 3


class LabNerMultiHeadForTokenClassification(LabNerPreTrainedModel):
    """
    A pretrained encoder and one independent O/B/I head per entity type.

    `logits` come back shaped `[batch, length, heads, 3]`, head `k` classifying
    `config.entity_labels[k]`, so a token can be inside entities of several types at
    once. The loss is each head's cross-entropy over its labelled positions, averaged
    over the heads that have any in the batch: every type weighs the same however
    frequent it is.
    """

    config_class = LabNerMultiHeadConfig

    def __init__(self, config: LabNerMultiHeadConfig) -> None:
        super().__init__(config)

        self.entity_labels = list(config.entity_labels)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(
            config.backbone_config.hidden_size, len(self.entity_labels) * BIO_CLASSES
        )

        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
    ) -> TokenClassifierOutput:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        logits = self.classifier(self.dropout(outputs.last_hidden_state))
        logits = logits.reshape(*logits.shape[:2], len(self.entity_labels), BIO_CLASSES)

        return TokenClassifierOutput(
            loss=None if labels is None else head_balanced_loss(logits, labels),
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def head_balanced_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Cross-entropy averaged within each head, then over the heads with a labelled position.

    `labels` is `[batch, length, heads]`, `-100` where no loss is computed. A batch with
    no labelled position at all gives a zero that still carries a gradient.
    """
    if labels.shape != logits.shape[:-1]:
        raise ValueError(
            f"labels shaped {tuple(labels.shape)} do not match logits {tuple(logits.shape)}; "
            "rows must be encoded with the model's entity_labels, in its order."
        )

    losses = F.cross_entropy(
        logits.reshape(-1, BIO_CLASSES),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).reshape_as(labels)

    labelled = (labels != IGNORE_INDEX).sum(dim=(0, 1))
    head_losses = losses.sum(dim=(0, 1)) / labelled.clamp_min(1)

    return head_losses.sum() / (labelled > 0).sum().clamp_min(1)
