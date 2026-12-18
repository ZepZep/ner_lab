"""A Transformer shared by one O/B/I head per entity type, each with its own CRF chain."""

from __future__ import annotations

import torch
from transformers.modeling_outputs import TokenClassifierOutput

from .chain import ConstrainedChain
from .configuration_lab_ner import LabNerMultiHeadCRFConfig
from .modeling_multihead import LabNerMultiHeadForTokenClassification
from .packing import IGNORE_INDEX, pack_chains, unpack_chains

HEAD_TAGS = {0: "O", 1: "B-ENTITY", 2: "I-ENTITY"}


class LabNerMultiHeadCRFForTokenClassification(LabNerMultiHeadForTokenClassification):
    """
    The multihead model with a linear-chain CRF over each head's tags.

    Encoder, classifier and head catalogue are `LabNerMultiHeadForTokenClassification`'s,
    so `logits` are the same `[batch, length, heads, 3]` emissions. Each head is a chain
    over the window's words with its own start, transition and end scores, all computed
    at once by one `ConstrainedChain` (D155, D160). The loss is each head's negative
    log-likelihood per labelled word, averaged over the heads with any (D158), the rule
    `head_balanced_loss` applies to cross-entropy, so the two multiheads weigh entity
    types alike. The emissions are not the model's prediction: `decode` is.

    Decoding and the marginals need to know where the words start, from `labels` as the
    rows `lab` encodes carry them, `-100` off each head's chain, or from a plain
    `word_mask`, true at each word's first token, which puts every head's chain on the
    same words. They return `[batch, length, heads]` tags, `-100` off the chain, and
    `[batch, length, heads, 3]` log-marginals, zero off the chain.
    """

    config_class = LabNerMultiHeadCRFConfig

    def __init__(self, config: LabNerMultiHeadCRFConfig) -> None:
        super().__init__(config)

        self.chain = ConstrainedChain(
            HEAD_TAGS,
            num_heads=len(self.entity_labels),
            constrain_transitions=config.constrain_transitions,
        )

        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
    ) -> TokenClassifierOutput:
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        if labels is not None:
            packed = pack_chains(outputs.logits, labels)
            outputs.loss = self.chain.loss(packed.emissions, packed.tags, packed.mask)

        return outputs

    def decode(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        word_mask=None,
    ) -> torch.Tensor:
        """Viterbi-decode each head's best tag path for a batch, as `decode_from_emissions`."""
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        return self.decode_from_emissions(outputs.logits, labels=labels, word_mask=word_mask)

    def decode_from_emissions(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Each head's Viterbi tag at every position, `[batch, length, heads]`, `-100` off it."""
        packed = self._pack(emissions, labels, word_mask)
        tags = self.chain.viterbi(packed.emissions, packed.mask)

        return unpack_chains(tags, packed, fill=IGNORE_INDEX)

    def marginals_from_emissions(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Each head's log-probability of each tag at every position, given its whole chain.

        `[batch, length, heads, 3]` in float32; a position off a head's chain is zero
        throughout, a filler no reader uses (D161).
        """
        packed = self._pack(emissions, labels, word_mask)
        log_marginals = self.chain.log_marginals(packed.emissions, packed.mask)

        return unpack_chains(log_marginals, packed, fill=0.0)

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
            words = torch.where(word_mask.bool(), 0, IGNORE_INDEX)
            labels = words.unsqueeze(-1).expand(*words.shape, len(self.entity_labels))

        return pack_chains(emissions, labels)
