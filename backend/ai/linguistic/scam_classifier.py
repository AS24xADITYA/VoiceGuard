"""Scam-intent classifier using fine-tuned multilingual XLM-RoBERTa.

Per 05 §3.2:
  - Architecture: Dual-head model (Binary head + Multi-label tactic categories)
  - Taxonomy: exactly 8 fixed categories (CRED_REQUEST, PAYMENT_DEMAND, URGENCY,
              AUTHORITY_IMPERSONATION, RELATIONSHIP_IMPERSONATION, ACCOUNT_THREAT,
              SECRECY, REMOTE_ACCESS)
  - Sliding window for long transcripts: 256 tokens with 64-token stride,
    aggregated via trimmed-max blend
  - Integrated Gradients attribution mapped to character offsets

IMPORTANT: This module must NOT import from app/, db/, or any web framework.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Final

import numpy as np
import structlog
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai.base import Component, SalientSpan, ScamIntentResult, TranscriptResult

log = structlog.get_logger()

TACTIC_CATEGORIES: Final[list[str]] = [
    "CRED_REQUEST",
    "PAYMENT_DEMAND",
    "URGENCY",
    "AUTHORITY_IMPERSONATION",
    "RELATIONSHIP_IMPERSONATION",
    "ACCOUNT_THREAT",
    "SECRECY",
    "REMOTE_ACCESS",
]

_STOPWORDS: Final[set[str]] = {
    "the", "and", "for", "are", "was", "were", "been", "being", "have", "has", "had",
    "that", "this", "these", "those", "with", "from", "your", "you", "our", "some",
    "yes", "not", "but", "can", "will", "just", "all", "what", "how", "who", "its",
    "it's", "she", "his", "her", "him", "they", "them", "there", "here", "well", "into",
}


class ScamIntentModel(nn.Module):
    """Dual-head multilingual transformer model for scam intent and tactics."""

    def __init__(
        self,
        base_model_name: str = "xlm-roberta-base",
        n_categories: int = len(TACTIC_CATEGORIES),
        dropout: float = 0.2,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.base_model_name = base_model_name
        self.n_categories = n_categories

        try:
            from transformers import AutoConfig, AutoModel

            if pretrained:
                self.encoder = AutoModel.from_pretrained(base_model_name)
            else:
                config = AutoConfig.from_pretrained(base_model_name)
                self.encoder = AutoModel.from_config(config)
            h_dim = self.encoder.config.hidden_size
        except Exception:
            # Fallback transformer representation if offline / testing
            h_dim = 768
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=h_dim, nhead=8, batch_first=True),
                num_layers=2,
            )

        self.dropout = nn.Dropout(dropout)
        self.binary_head = nn.Linear(h_dim, 2)
        self.category_head = nn.Linear(h_dim, n_categories)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (binary_logits, category_logits)."""
        if inputs_embeds is not None:
            out = self.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # Extract pooled representation from <s> / [CLS] token (index 0)
        if hasattr(out, "last_hidden_state"):
            pooled = out.last_hidden_state[:, 0]
        else:
            pooled = out[:, 0]

        pooled = self.dropout(pooled)
        binary_logits = self.binary_head(pooled)
        category_logits = self.category_head(pooled)
        return binary_logits, category_logits


def compute_integrated_gradients_tokens(
    model: ScamIntentModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_class: int = 1,
    steps: int = 15,
) -> np.ndarray:
    """Compute token-level Integrated Gradients attribution.

    Approximates path integral of gradients from a zero embedding baseline to the input.
    """
    if not hasattr(model.encoder, "embeddings"):
        # Fallback if embeddings layer is not standard
        return np.ones(input_ids.shape[1], dtype=np.float32) / input_ids.shape[1]

    embeddings_layer = model.encoder.embeddings.word_embeddings
    input_embeds = embeddings_layer(input_ids).detach()  # (1, T, D)
    baseline_embeds = torch.zeros_like(input_embeds)

    alphas = torch.linspace(0.0, 1.0, steps, device=input_ids.device)
    accum_grads = torch.zeros_like(input_embeds)

    for alpha in alphas:
        interpolated = baseline_embeds + alpha * (input_embeds - baseline_embeds)
        interpolated.requires_grad_(True)

        binary_logits, _ = model(inputs_embeds=interpolated, attention_mask=attention_mask)
        score = binary_logits[0, target_class]
        grads = torch.autograd.grad(score, interpolated)[0]
        accum_grads += grads / steps

    # Integrated Gradients = (input - baseline) * average_gradients
    delta = input_embeds - baseline_embeds
    ig = (delta * accum_grads).sum(dim=-1).squeeze(0)  # (T,)
    ig_np = ig.detach().cpu().numpy()
    # Normalize absolute weights
    abs_weights = np.maximum(0.0, ig_np)
    total = np.sum(abs_weights)
    return (abs_weights / total) if total > 1e-8 else abs_weights


class ScamIntentClassifier(Component):
    """Component providing scam probability, tactic breakdowns, and salient span attribution."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        base_model: str = "xlm-roberta-base",
        device: str = "cpu",
        category_threshold: float = 0.40,
        version: str = "scam-xlm-roberta-v1.1",
    ) -> None:
        self._name: Final[str] = "scam_classifier"
        self._version = version
        self.model_path = Path(model_path) if model_path else None
        self.base_model = base_model
        self.device = torch.device(device)
        self.category_threshold = category_threshold

        self.model: ScamIntentModel | None = None
        self.tokenizer: Any = None
        self._is_loaded = False
        self._load_ms = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    def is_loaded(self) -> bool:
        return self._is_loaded

    def load(self) -> None:
        """Load tokenizer and model weights."""
        start = time.perf_counter()
        try:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        except Exception:
            self.tokenizer = None

        self.model = ScamIntentModel(base_model_name=self.base_model, pretrained=False)
        target_path = None
        if self.model_path:
            candidates = [
                self.model_path,
                Path("backend") / self.model_path,
                Path(__file__).parent.parent.parent / self.model_path,
            ]
        else:
            candidates = [
                Path("models/scam_model.pt"),
                Path("backend/models/scam_model.pt"),
                Path(__file__).parent.parent.parent / "models" / "scam_model.pt",
                Path("models/scam-smoketest-v0.pt"),
                Path("backend/models/scam-smoketest-v0.pt"),
                Path(__file__).parent.parent.parent / "models" / "scam-smoketest-v0.pt",
            ]
        for cand in candidates:
            if cand.is_file():
                target_path = cand
                break

        if target_path and target_path.is_file():
            try:
                state_dict = torch.load(target_path, map_location="cpu", weights_only=False)
            except TypeError:
                state_dict = torch.load(target_path, map_location="cpu")
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()
        self._is_loaded = True
        self._load_ms = int((time.perf_counter() - start) * 1000)

    def warmup(self) -> None:
        """Warm up model with sample inference."""
        if not self._is_loaded or self.model is None:
            self.load()

    def _build_windows(self, text: str) -> list[tuple[int, int, str]]:
        """Build overlapping sentence/clause and token-length windows with character offsets.

        Matches the short-to-medium utterance scale of fine-tuning while preserving
        long-range context, preventing multi-turn greetings/filler from diluting
        coercive scam requests.
        """
        n_chars = len(text)
        # Collect sentence spans: (start_char, end_char)
        sent_spans: list[tuple[int, int]] = []
        for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|\n|$)", text):
            s_start, s_end = m.start(), m.end()
            while s_start < s_end and text[s_start].isspace():
                s_start += 1
            while s_end > s_start and text[s_end - 1].isspace():
                s_end -= 1
            if s_end > s_start:
                sent_spans.append((s_start, s_end))

        if not sent_spans:
            return [(0, n_chars, text)]

        windows: list[tuple[int, int, str]] = []
        seen_ranges: set[tuple[int, int]] = set()

        def _add_window(ws: int, we: int) -> None:
            if (ws, we) not in seen_ranges and we > ws:
                seen_ranges.add((ws, we))
                windows.append((ws, we, text[ws:we]))

        # Short input (<= 55 words and <= 2 sentences): single full window
        total_words = len(text.split())
        if len(sent_spans) <= 2 and total_words <= 55:
            _add_window(0, n_chars)
            return windows

        # Sentence-group sliding windows (~35-65 words with ~half-window stride for speed & balance)
        idx = 0
        while idx < len(sent_spans):
            w_start = sent_spans[idx][0]
            j = idx
            word_count = 0
            while j < len(sent_spans):
                s_words = len(text[sent_spans[j][0] : sent_spans[j][1]].split())
                if j > idx and word_count + s_words > 65:
                    break
                word_count += s_words
                j += 1
                if word_count >= 35 and (j - idx) >= 2:
                    break
            w_end = sent_spans[j - 1][1]
            _add_window(w_start, w_end)
            if j >= len(sent_spans):
                break
            step_sents = max(1, (j - idx) // 2)
            idx += step_sents

        # Also include wider ~160-word context windows for long transcripts
        if total_words > 80:
            word_matches = list(re.finditer(r"\S+", text))
            step = 100
            win_w = 160
            for start_w in range(0, len(word_matches), step):
                end_w = min(len(word_matches) - 1, start_w + win_w - 1)
                _add_window(word_matches[start_w].start(), word_matches[end_w].end())
                if end_w == len(word_matches) - 1:
                    break
        else:
            _add_window(0, n_chars)

        return windows

    @staticmethod
    def _expand_to_word_bounds(text: str, c_start: int, c_end: int) -> tuple[int, int]:
        """Expand subword token offsets cleanly to full alphanumeric word boundaries."""
        while c_start > 0 and (text[c_start - 1].isalnum() or text[c_start - 1] in ",'_-"):
            if text[c_start - 1] == "," and c_start >= 2 and not (text[c_start - 2].isdigit() and text[c_start].isdigit()):
                break
            c_start -= 1
        while c_end < len(text) and (text[c_end].isalnum() or text[c_end] in "'_-"):
            c_end += 1
        while c_start < c_end and text[c_start] in ",._-":
            c_start += 1
        while c_end > c_start and text[c_end - 1] in ",._-":
            c_end -= 1
        return c_start, c_end

    def score(self, transcript_input: TranscriptResult | str) -> ScamIntentResult:
        """Classify scam intent and identify triggered tactics and salient text spans.

        Args:
            transcript_input: TranscriptResult from Transcriber or raw text.

        Returns:
            ScamIntentResult with scam probability, per-category scores, and salient spans.
        """
        if not self._is_loaded or self.model is None:
            self.load()

        start_t = time.perf_counter()
        text = transcript_input.text if isinstance(transcript_input, TranscriptResult) else transcript_input
        text = text.strip()

        if not text or len(text.split()) < 2:
            return ScamIntentResult(
                scam_probability=0.0,
                category_scores={cat: 0.0 for cat in TACTIC_CATEGORIES},
                triggered_categories=[],
                category_threshold=self.category_threshold,
                salient_spans=[],
                n_windows=0,
                model_version=self.version,
                inference_ms=int((time.perf_counter() - start_t) * 1000),
            )

        assert self.model is not None
        windows = self._build_windows(text)
        win_texts = [w[2] for w in windows]

        # Batch inference across all windows
        win_offsets: list[np.ndarray] = []
        win_input_ids_list: list[torch.Tensor] = []
        win_masks_list: list[torch.Tensor] = []

        if self.tokenizer is not None:
            encoding = self.tokenizer(
                win_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
                return_offsets_mapping=True,
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            offset_mappings = encoding["offset_mapping"].cpu().numpy()
            for idx_w in range(len(win_texts)):
                win_input_ids_list.append(input_ids[idx_w : idx_w + 1])
                win_masks_list.append(attention_mask[idx_w : idx_w + 1])
                win_offsets.append(offset_mappings[idx_w])
        else:
            # Fallback token tensor if tokenizer not downloaded
            seqs = [[hash(w) % 10000 for w in wt.split()[:256]] for wt in win_texts]
            max_len = max(len(s) for s in seqs)
            padded_ids = [s + [0] * (max_len - len(s)) for s in seqs]
            padded_masks = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
            input_ids = torch.tensor(padded_ids, dtype=torch.long, device=self.device)
            attention_mask = torch.tensor(padded_masks, dtype=torch.long, device=self.device)
            for idx_w in range(len(win_texts)):
                win_input_ids_list.append(input_ids[idx_w : idx_w + 1])
                win_masks_list.append(attention_mask[idx_w : idx_w + 1])
                win_offsets.append(np.zeros((max_len, 2), dtype=int))

        safe_preview = text[:80].encode("ascii", "backslashreplace").decode("ascii")
        log.info(
            "scam_input_tensor_stats",
            text_preview=safe_preview,
            n_windows=len(win_texts),
            input_ids_shape=list(input_ids.shape),
        )

        with torch.no_grad():
            b_logits, c_logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            win_scam_probs = F.softmax(b_logits, dim=-1)[:, 1].cpu().numpy()
            win_cat_probs = torch.sigmoid(c_logits).cpu().numpy()

        n_wins = len(win_texts)
        if n_wins == 1:
            scam_prob = float(win_scam_probs[0])
            agg_cat_probs = win_cat_probs[0]
        else:
            sorted_p = sorted((float(p) for p in win_scam_probs), reverse=True)
            active = [p for p in sorted_p if p >= 0.55]
            if len(active) >= 2:
                scam_prob = 0.55 * sorted_p[0] + 0.45 * float(np.mean(active[:3]))
            elif len(active) == 1:
                scam_prob = 0.65 * sorted_p[0] + 0.35 * float(np.mean(sorted_p[: min(3, len(sorted_p))]))
            else:
                # No window crossed threshold: blend peak with full-call mean so single noisy turns don't dominate
                scam_prob = 0.45 * sorted_p[0] + 0.55 * float(np.mean(sorted_p))
            agg_cat_probs = np.max(win_cat_probs, axis=0)

        category_scores = {
            cat: round(float(agg_cat_probs[i]), 3) for i, cat in enumerate(TACTIC_CATEGORIES)
        }
        triggered = [
            cat for cat, s in category_scores.items() if s >= self.category_threshold
        ]

        # Run Integrated Gradients attribution on the peak-scoring window (only when risk signal exists)
        best_win_idx = int(np.argmax(win_scam_probs))
        win_char_start, win_char_end, _ = windows[best_win_idx]
        best_input_ids = win_input_ids_list[best_win_idx]
        best_mask = win_masks_list[best_win_idx]
        best_offsets = win_offsets[best_win_idx]

        salient_spans: list[SalientSpan] = []
        if scam_prob >= 0.30 or triggered:
            try:
                with torch.enable_grad():
                    token_weights = compute_integrated_gradients_tokens(
                        self.model, best_input_ids, best_mask, target_class=1
                    )

                ranked_token_indices = np.argsort(token_weights)[::-1]
                for t_idx in ranked_token_indices:
                    if len(salient_spans) >= 5:
                        break
                    w = float(token_weights[t_idx])
                    if w < 0.04:
                        continue

                    rel_start, rel_end = int(best_offsets[t_idx][0]), int(best_offsets[t_idx][1])
                    if rel_end <= rel_start:
                        continue

                    abs_start = win_char_start + rel_start
                    abs_end = win_char_start + rel_end
                    abs_start, abs_end = self._expand_to_word_bounds(text, abs_start, abs_end)

                    if abs_end > abs_start and abs_end <= len(text):
                        span_text = text[abs_start:abs_end]
                        cleaned = span_text.strip()
                        if (
                            len(cleaned) < 3
                            or not any(ch.isalnum() for ch in cleaned)
                            or cleaned.lower() in _STOPWORDS
                        ):
                            continue
                        overlap = any(
                            not (abs_end <= s.start or abs_start >= s.end) for s in salient_spans
                        )
                        if not overlap:
                            salient_spans.append(
                                SalientSpan(
                                    start=abs_start,
                                    end=abs_end,
                                    weight=round(w, 3),
                                    text=span_text,
                                )
                            )
                salient_spans.sort(key=lambda s: s.start)
            except Exception as e:
                log.warning("salient_span_attribution_failed", error=str(e))

        return ScamIntentResult(
            scam_probability=round(scam_prob, 4),
            category_scores=category_scores,
            triggered_categories=triggered,
            category_threshold=self.category_threshold,
            salient_spans=salient_spans,
            n_windows=n_wins,
            model_version=self.version,
            inference_ms=int((time.perf_counter() - start_t) * 1000),
        )
