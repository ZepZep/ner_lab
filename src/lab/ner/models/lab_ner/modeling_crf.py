"""A Transformer encoder with a CRF over the BIO tags of a window's words."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers.modeling_outputs import TokenClassifierOutput

from .chain import ConstrainedChain
from .configuration_lab_ner import LabNerCRFConfig
from .modeling_lab_ner import LabNerPreTrainedModel
from .packing import IGNORE_INDEX, pack_chains, unpack_chains


class LabNerCRFForTokenClassification(LabNerPreTrainedModel):
    """
    A pretrained encoder, a linear emission layer, and a CRF over BIO tags.

    The chain runs over the window's words — the first token of each — not over its
    tokens (D154, D156): the encoder still reads every token, so each word's emission
    carries its pieces' context, but transitions link one word to the next. Calling the
    model returns the emissions as `logits` and, given `labels`, the chain's negative
    log-likelihood per labelled word as `loss` (D158), so a standard `Trainer` drives it
    unchanged. The emissions are not the model's prediction: `decode` is.

    Decoding and the marginals need to know where the words start. `labels` says so as
    the rows `lab` encodes carry them: `-100` everywhere but each word's first token,
    prediction rows included. `word_mask` says so plainly — true at each word's first
    token — and is what a caller without `lab` builds from the tokenizer's `word_ids()`.
    With `constrain_transitions` the BIO transitions no well-formed sequence takes are
    excluded outright (D155).
    """

    config_class = LabNerCRFConfig

    def __init__(self, config: LabNerCRFConfig) -> None:
        super().__init__(config)

        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.backbone_config.hidden_size, config.num_labels)
        self.chain = ConstrainedChain(
            config.id2label, num_heads=1, constrain_transitions=config.constrain_transitions
        )

        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs,
    ) -> TokenClassifierOutput:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs,
        )
        emissions = self.classifier(self.dropout(outputs.last_hidden_state))

        loss = None

        if labels is not None:
            packed = pack_chains(emissions.unsqueeze(2), labels.unsqueeze(2))
            loss = self.chain.loss(packed.emissions, packed.tags, packed.mask)

        return TokenClassifierOutput(
            loss=loss,
            logits=emissions,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def decode(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        word_mask=None,
        **kwargs,
    ) -> torch.Tensor:
        """Viterbi-decode the best tag path for a batch of inputs, as `decode_from_emissions`."""
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs,
        )

        return self.decode_from_emissions(outputs.logits, labels=labels, word_mask=word_mask)

    def decode_from_emissions(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The Viterbi tag of every word's first token, `[batch, length]`, `-100` elsewhere."""
        packed = self._pack(emissions, labels, word_mask)
        tags = self.chain.viterbi(packed.emissions, packed.mask)

        return unpack_chains(tags, packed, fill=IGNORE_INDEX).squeeze(2)

    def marginals_from_emissions(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Each position's log-probability of each tag given the whole chain, `[batch, length, tags]`.

        Forward-backward over the emissions and the learned start, transition and end
        scores, in float32. Log rather than plain probabilities, so a softmax over the
        result returns the marginals unchanged and they can stand where logits are
        expected. A position off the chain is zero throughout, a filler no reader uses
        (D161).
        """
        packed = self._pack(emissions, labels, word_mask)
        log_marginals = self.chain.log_marginals(packed.emissions, packed.mask)

        return unpack_chains(log_marginals, packed, fill=0.0).squeeze(2)

    def _pack(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor | None,
        word_mask: torch.Tensor | None,
    ):
        if labels is not None and word_mask is not None:
            raise ValueError(
                "Pass either labels or word_mask to say where the words start, not both."
            )

        if word_mask is not None:
            labels = torch.where(word_mask.bool(), 0, IGNORE_INDEX)

        return pack_chains(emissions.unsqueeze(2), None if labels is None else labels.unsqueeze(2))
