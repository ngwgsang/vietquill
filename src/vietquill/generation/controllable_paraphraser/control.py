"""Control schema of joint (Chimera) checkpoints, read from ``vietquill_control.json``.

Prefix format: ``T_QUES SEM_80 SYN_70 LEX_50 : <text>``. The leading token tells the
single model whether the source is a question or a sentence, ``*_NA`` means "no request"
for an axis, and ``LEX`` is relative to the word overlap that is normal at the requested
semantic level (50 = normal, lower = fewer shared words).
"""

import json
import logging
import math
import os
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from transformers import LogitsProcessor

logger = logging.getLogger(__name__)

CONTROL_FILE = "vietquill_control.json"
AXES = ("SEM", "SYN", "LEX")
AUTO_KIND = "auto"
# Source length used in training; long inputs are truncated here, not at the output length.
MAX_SOURCE_LENGTH = 192
# Combinations seen fewer times than this in training are unreliable (copying, repetition).
MIN_COMBO_COUNT = 5
_HUB_KWARGS = ("token", "revision", "cache_dir", "local_files_only")

Bins = Dict[str, Optional[int]]


def nfc(text: str) -> str:
    """NFC-normalizes and strips text, as done for the training data."""
    return unicodedata.normalize("NFC", text).strip()


def _polyval(coefficients: List[float], x: float) -> float:
    value = 0.0
    for c in coefficients:
        value = value * x + c
    return value


class ControlSchema:
    """Turns requested quality levels into the control prefix a joint checkpoint expects."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.gap: int = config["qc_gap"]
        self.bins: List[int] = config["qc_bins"]
        self.order: List[str] = config["qc_order"]
        self.type_tokens: Dict[str, str] = config.get("type_tokens") or {}
        self.is_lexical_relative: bool = config.get("lex_mode") == "residual"
        self.word_segmenter: Optional[str] = config.get("sem_word_segmenter")
        self._combos = {None: self._parse_combos(config.get("combo_counts"))}
        for kind, counts in (config.get("combo_counts_by_type") or {}).items():
            self._combos[kind] = self._parse_combos(counts)

    @staticmethod
    def _parse_combos(counts: Optional[Dict[str, int]]) -> Dict[Tuple[int, ...], int]:
        return {tuple(map(int, k.split("_"))): n for k, n in (counts or {}).items()}

    @classmethod
    def from_pretrained(cls, hub_id: str, **kwargs) -> Optional["ControlSchema"]:
        """Loads the schema of a checkpoint; returns None when it has no control file."""
        if os.path.isdir(hub_id):
            path = os.path.join(hub_id, CONTROL_FILE)
            if not os.path.exists(path):
                return None
        else:
            hub_kwargs = {k: kwargs[k] for k in _HUB_KWARGS if k in kwargs}
            try:
                path = hf_hub_download(hub_id, CONTROL_FILE, **hub_kwargs)
            except LocalEntryNotFoundError:
                logger.warning(
                    "Could not check %s for %s (offline and not cached); "
                    "treating it as a checkpoint without a control schema.",
                    hub_id, CONTROL_FILE,
                )
                return None
            except EntryNotFoundError:
                return None
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @property
    def control_tokens(self) -> List[str]:
        return (
            [f"{axis}_{v}" for axis in self.order for v in self.bins]
            + list(self.config["na_tokens"])
            + list(self.type_tokens.values())
        )

    def control_token_ids(self, tokenizer) -> List[int]:
        """Ids of all control tokens; fails if the tokenizer would split or drop any of them."""
        tokens = self.control_tokens
        ids = tokenizer.convert_tokens_to_ids(tokens)
        missing = [t for t, i in zip(tokens, ids) if i is None or i == tokenizer.unk_token_id]
        if missing:
            raise ValueError(f"Tokenizer does not know control tokens {missing[:5]}")
        return ids

    def resolve_kind(self, text: str, kind: Optional[str] = AUTO_KIND) -> Optional[str]:
        """Returns "question", "sentence" or None (no type token) for a source text."""
        if kind is None or not self.type_tokens:
            return None
        if kind == AUTO_KIND:
            return "question" if text.strip().endswith("?") else "sentence"
        if kind not in self.type_tokens:
            raise ValueError(
                f"Invalid kind: {kind!r}. Choose from {[AUTO_KIND, *self.type_tokens]} or None"
            )
        return kind

    def quantize(self, value: float) -> int:
        low, high = self.bins[0], self.bins[-1]
        q = low + math.floor((float(value) - low) / self.gap + 0.5) * self.gap
        return int(max(low, min(high, q)))

    def to_relative_lexical(self, lexical: float, semantic: float) -> float:
        """Converts absolute word overlap (0-100) to the relative scale of the LEX token."""
        c = self.config
        expected = _polyval(c["lex_fit"], float(semantic))
        return c["lex_res_center"] + c["lex_res_scale"] * (float(lexical) - expected)

    def resolve_bins(
        self,
        semantic: Optional[float] = None,
        syntactic: Optional[float] = None,
        lexical: Optional[float] = None,
        lexical_relative: Optional[float] = None,
        kind: Optional[str] = None,
        snap: bool = True,
    ) -> Bins:
        """
        Maps requested levels to token bins (None = ``*_NA``).

        With ``snap``, a fully specified combination that is rare in the training data of
        this kind of text is moved to the nearest one with enough examples.
        """
        if lexical is not None and lexical_relative is not None:
            raise ValueError("Pass either lexical or lexical_relative, not both")
        lex = lexical
        if self.is_lexical_relative:
            lex = lexical_relative
            if lexical is not None:
                medians = (self.config.get("median_bins_by_type") or {}).get(
                    kind, self.config["median_bins"]
                )
                reference = semantic if semantic is not None else medians["SEM"]
                lex = self.to_relative_lexical(lexical, reference)
        elif lexical_relative is not None:
            raise ValueError("This checkpoint was not trained with relative lexical control")

        requested = {"SEM": semantic, "SYN": syntactic, "LEX": lex}
        bins = {
            axis: None if requested[axis] is None else self.quantize(requested[axis])
            for axis in self.order
        }
        if snap and None not in bins.values():
            bins = self._snap(bins, kind)
        return bins

    def _snap(self, bins: Bins, kind: Optional[str]) -> Bins:
        counts = self._combos.get(kind) or self._combos[None]
        current = tuple(bins[axis] for axis in self.order)
        if not counts or counts.get(current, 0) >= MIN_COMBO_COUNT:
            return bins
        known = [c for c, n in counts.items() if n >= MIN_COMBO_COUNT]
        if not known:
            return bins
        nearest = min(known, key=lambda c: sum(abs(a - b) for a, b in zip(c, current)))
        return dict(zip(self.order, nearest))

    def format_input(self, text: str, bins: Optional[Bins], kind: Optional[str]) -> str:
        """Builds the model input; ``bins=None`` requests nothing on any axis."""
        bins = bins or {}
        parts = [self.type_tokens[kind]] if kind else []
        for axis in self.order:
            value = bins.get(axis)
            parts.append(f"{axis}_NA" if value is None else f"{axis}_{value}")
        return f"{' '.join(parts)} : {nfc(text)}"


def load_control_tokenizer(hub_id: str, **kwargs):
    """
    Loads the tokenizer of a joint checkpoint. These are saved by transformers 5 as a bare
    ``tokenizer.json``, which AutoTokenizer in transformers 4 cannot resolve.
    """
    hub_kwargs = {k: kwargs[k] for k in _HUB_KWARGS if k in kwargs}
    try:
        from transformers import TokenizersBackend
    except ImportError:
        from transformers import PreTrainedTokenizerFast

        if os.path.isdir(hub_id):
            path = os.path.join(hub_id, "tokenizer.json")
        else:
            path = hf_hub_download(hub_id, "tokenizer.json", **hub_kwargs)
        return PreTrainedTokenizerFast(
            tokenizer_file=path, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
        )
    return TokenizersBackend.from_pretrained(hub_id, **hub_kwargs)


class ControlGuidance(LogitsProcessor):
    """
    Amplifies the effect of the control tokens while decoding:
    ``ref + (1 + guidance) * (controlled - ref)`` on log-probabilities, where ``ref`` comes
    from the same source with every axis set to ``*_NA``.
    """

    def __init__(self, model, input_ids, attention_mask, guidance: float):
        self.model = model
        self.weight = 1.0 + guidance
        self.attention_mask = attention_mask
        self.encoder_states = model.get_encoder()(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

    def __call__(self, input_ids, scores):
        repeats = input_ids.shape[0] // self.encoder_states.shape[0]
        logits = self.model(
            encoder_outputs=(self.encoder_states.repeat_interleave(repeats, 0),),
            attention_mask=self.attention_mask.repeat_interleave(repeats, 0),
            decoder_input_ids=input_ids,
            use_cache=False,
        ).logits[:, -1, : scores.shape[-1]]
        ref = torch.log_softmax(logits.float(), dim=-1)
        # Beam search passes log-probabilities with banned tokens already at -inf. Normalizing
        # them again would shift each beam by a different constant and distort the ranking.
        return ref + self.weight * (scores.float() - ref)
