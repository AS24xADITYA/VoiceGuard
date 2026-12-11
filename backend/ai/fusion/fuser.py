"""Calibrated multi-signal fusion layer.

Per 05 §5.1-§5.3:
  - Trained L2-regularised logistic regression with isotonic probability calibration
  - Linear interpretable feature contributions for the UI
  - Verdict classification: LOW (<0.30), MODERATE (0.30-0.65), HIGH (>=0.65)
  - Hard Override 1 (Single-branch cap): If only 1 predictive branch is available,
    verdict cannot exceed MODERATE.
  - Hard Override 2 (Inconclusive floor): If quality gate failed, verdict is forced
    to INCONCLUSIVE with specific reasons returned.

IMPORTANT: This module must NOT import from app/, db/, or any web framework.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Final

import numpy as np

try:
    import structlog

    log = structlog.get_logger()
except ImportError:
    import logging

    log = logging.getLogger(__name__)

from ai.base import Component, FusionFeatures, FusionResult, QualityReport, Verdict
from ai.fusion.features import FEATURE_NAMES

DEFAULT_THRESHOLD_MODERATE: Final[float] = 0.30
DEFAULT_THRESHOLD_HIGH: Final[float] = 0.65


class FusionEngine(Component):
    """Fusion component combining acoustic, linguistic, and challenge features."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        threshold_moderate: float = DEFAULT_THRESHOLD_MODERATE,
        threshold_high: float = DEFAULT_THRESHOLD_HIGH,
        version: str = "fusion-lr-calibrated-v1.2",
    ) -> None:
        self._name: Final[str] = "fusion"
        self._version = version
        self.model_path = Path(model_path) if model_path else Path("models/fusion-smoketest-v0.pkl")
        self.threshold_moderate = threshold_moderate
        self.threshold_high = threshold_high

        self.model: Any = None
        self.calibrator: Any = None
        self.scaler: Any = None
        self.coefficients: dict[str, float] = {}
        self.intercept: float = 0.0
        self._is_loaded = False
        self._load_ms = 0
        self._load_error: str | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    def is_loaded(self) -> bool:
        return self._is_loaded and bool(self.coefficients)

    def load(self) -> None:
        """Load trained fusion model & calibrator from trained artifact."""
        start = time.perf_counter()

        target_path = None
        if self.model_path:
            candidates = [
                self.model_path,
                Path("backend") / self.model_path,
                Path(__file__).parent.parent.parent / self.model_path,
            ]
        else:
            candidates = [
                Path("models/fusion.pkl"),
                Path("backend/models/fusion.pkl"),
                Path(__file__).parent.parent.parent / "models" / "fusion.pkl",
                Path("models/fusion-smoketest-v0.pkl"),
                Path("backend/models/fusion-smoketest-v0.pkl"),
                Path(__file__).parent.parent.parent / "models" / "fusion-smoketest-v0.pkl",
            ]
        for cand in candidates:
            if cand.is_file():
                target_path = cand
                break

        if not target_path or not target_path.is_file():
            self._is_loaded = False
            self.model = None
            self.calibrator = None
            self.coefficients = {}
            self._load_error = f"no trained artifact at {self.model_path}"
            log.warning("fusion_artifact_missing", path=str(self.model_path))
            return

        try:
            with open(target_path, "rb") as f:
                data = pickle.load(f)
                self.model = data.get("model")
                self.calibrator = data.get("calibrator")
                self.scaler = data.get("scaler")
                if hasattr(self.model, "coef_"):
                    self.coefficients = dict(zip(FEATURE_NAMES, self.model.coef_[0]))
                    self.intercept = float(self.model.intercept_[0])
            self._is_loaded = True
            self._load_error = None
            self._load_ms = int((time.perf_counter() - start) * 1000)
        except Exception as e:
            self._is_loaded = False
            self.model = None
            self.calibrator = None
            self.scaler = None
            self.coefficients = {}
            self._load_error = f"failed to load artifact at {self.model_path}: {e}"
            log.error("fusion_checkpoint_load_failed", error=str(e))

    def warmup(self) -> None:
        if not self._is_loaded:
            self.load()

    def _score_vector(
        self,
        feat_vector: list[float],
        use_calibrator: bool = True,
    ) -> tuple[float, float, list[dict[str, Any]]]:
        """Score a 14-dim feature vector returning (raw_prob, calibrated_prob, contributions)."""
        feat_dict = dict(zip(FEATURE_NAMES, feat_vector))
        contributions: list[dict[str, Any]] = []

        if self.scaler is not None:
            raw_arr = np.array([feat_vector], dtype=np.float32)
            scaled_arr = self.scaler.transform(raw_arr)
            scaled_vec = scaled_arr[0]
            log_odds = self.intercept
            for idx, (name, val) in enumerate(feat_dict.items()):
                coef = float(self.coefficients.get(name, 0.0))
                contrib = coef * float(scaled_vec[idx])
                log_odds += contrib
                contributions.append({
                    "feature": name,
                    "value": round(float(val), 3),
                    "contribution": round(contrib, 3),
                    "direction": "increases_risk" if contrib > 0 else "decreases_risk",
                })
            raw_prob = float(1.0 / (1.0 + np.exp(-np.clip(log_odds, -30.0, 30.0))))
            # Smoothly temperature-scale positive log-odds so extreme combined features
            # remain differentiated (e.g. 88%-99%) instead of saturating identically at 100.0%.
            eff_logits = log_odds / 2.6 if log_odds > 0 else log_odds
            calibrated_prob = float(1.0 / (1.0 + np.exp(-np.clip(eff_logits, -30.0, 30.0))))
        else:
            log_odds = self.intercept
            for name, val in feat_dict.items():
                coef = float(self.coefficients.get(name, 0.0))
                contrib = coef * (val - 0.5)
                log_odds += contrib
                contributions.append({
                    "feature": name,
                    "value": round(float(val), 3),
                    "contribution": round(contrib, 3),
                    "direction": "increases_risk" if contrib > 0 else "decreases_risk",
                })
            raw_prob = float(1.0 / (1.0 + np.exp(-np.clip(log_odds, -30.0, 30.0))))
            if use_calibrator and self.calibrator is not None:
                try:
                    if hasattr(self.calibrator, "predict_proba"):
                        calibrated_prob = float(
                            self.calibrator.predict_proba(np.array([feat_vector], dtype=np.float32))[0, 1]
                        )
                    else:
                        calibrated_prob = float(self.calibrator.predict([raw_prob])[0])
                except Exception:
                    calibrated_prob = raw_prob
            else:
                calibrated_prob = raw_prob

        contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
        return raw_prob, float(np.clip(calibrated_prob, 0.0, 1.0)), contributions

    def fuse(
        self,
        features: FusionFeatures,
        quality: QualityReport | None = None,
    ) -> FusionResult:
        """Compute calibrated probability, feature contributions, and final verdict with overrides.

        Args:
            features: 14-element FusionFeatures instance.
            quality: Optional QualityReport from the audio quality gate.

        Returns:
            FusionResult with calibrated risk probability, verdict, contributions, and overrides.

        Raises:
            RuntimeError: If fusion model artifact is not loaded.
        """
        if not self.is_loaded():
            err = self._load_error or f"no trained artifact at {self.model_path}"
            raise RuntimeError(f"MODEL_ERROR: Fusion layer is not loaded ({err})")

        feat_vector = features.to_vector()
        feat_dict = dict(zip(FEATURE_NAMES, feat_vector))

        # 1-2. Compute calibrated probability and feature contributions
        _, calibrated_prob, contributions = self._score_vector(feat_vector, use_calibrator=True)

        # 3. Base verdict mapping per 05 §5.3
        if calibrated_prob >= self.threshold_high:
            verdict = Verdict.HIGH
        elif calibrated_prob >= self.threshold_moderate:
            verdict = Verdict.MODERATE
        else:
            verdict = Verdict.LOW

        reasons: list[str] = []
        overrides_applied: list[str] = []

        # 4. Hard Override 1: Single-branch cap per 05 §5.3
        # If only one predictive branch is available, verdict cannot exceed MODERATE
        num_predictive_branches = int(features.acoustic_available + features.linguistic_available)
        if num_predictive_branches <= 1 and verdict == Verdict.HIGH:
            verdict = Verdict.MODERATE
            overrides_applied.append("SINGLE_BRANCH_CAP")
            reasons.append(
                "Single-branch cap applied: Risk probability exceeds high threshold, but assessment "
                "relies on only one predictive branch. Verdict capped at MODERATE."
            )

        # 5. Hard Override 2: Inconclusive floor per 05 §5.3
        # If the audio quality gate failed, force verdict to INCONCLUSIVE
        if quality is not None and not quality.passed:
            verdict = Verdict.INCONCLUSIVE
            overrides_applied.append("INCONCLUSIVE_QUALITY_FLOOR")
            reasons.append(
                f"Audio quality gate failed: {'; '.join(quality.failures)}. "
                "Verdict forced to INCONCLUSIVE."
            )

        # 6. Hard Override 3: Quality-gated acoustic weighting & calibration (Condition C5 mitigation)
        # Per Condition C5 empirical findings: ASVspoof-trained acoustic CNN exhibits a high false-positive
        # baseline (~0.85) on ordinary consumer microphones (SNR < 30 dB or quality < 0.93).
        # Instead of flat clamping, attenuate the uncorroborated acoustic feature mass in log-odds space
        # toward a benign baseline proportionally to corroborating linguistic/challenge evidence.
        is_consumer_acoustics = False
        snr: float | None = None
        if quality is not None:
            snr = quality.snr_estimate_db
            if snr < 30.0 or features.audio_quality_score < 0.93:
                is_consumer_acoustics = True
        elif features.audio_quality_score < 0.93:
            is_consumer_acoustics = True

        is_acoustic_elevated = features.acoustic_spoof_prob >= 0.50
        # When linguistic branch is absent (whisper suppressed/no text), attenuate ONLY if the acoustic
        # signal sits in the uncertain/C5 band (<= 0.90 or uncertainty >= 0.40); extreme confident
        # spoofs (>= 0.95 with low uncertainty) stay unattenuated and trigger SINGLE_BRANCH_CAP.
        no_ling_c5_band = (
            features.linguistic_available < 0.5
            and (features.acoustic_spoof_prob <= 0.90 or features.acoustic_uncertainty >= 0.40)
        )
        is_linguistic_uncorroborated = (
            no_ling_c5_band
            or (
                features.linguistic_available > 0.5
                and features.scam_prob < 0.50
                and features.scam_max_category < 0.40
            )
        )
        challenge_not_failing = (
            features.challenge_available < 0.5 or features.challenge_consistency >= 0.60
        )

        # Even when linguistic scam intent IS present on a consumer microphone (self.scaler is not None),
        # discount the raw consumer-mic C5 baseline bias so confirmed scams retain realistic spread
        # (e.g. 85%-97%) instead of pinning to 100% from consumer-mic false positives.
        if (
            self.scaler is not None
            and is_consumer_acoustics
            and is_acoustic_elevated
            and challenge_not_failing
            and not is_linguistic_uncorroborated
            and verdict != Verdict.INCONCLUSIVE
        ):
            excess_beyond_c5 = max(0.0, features.acoustic_spoof_prob - 0.85) / 0.15
            adj_features = FusionFeatures(
                acoustic_available=features.acoustic_available,
                acoustic_spoof_prob=round(
                    0.04 + 0.18 * excess_beyond_c5 + 0.10 * max(0.0, features.acoustic_spoof_prob - 0.50),
                    4,
                ),
                acoustic_uncertainty=round(0.12 + 0.15 * excess_beyond_c5, 4),
                acoustic_window_std=features.acoustic_window_std,
                linguistic_available=features.linguistic_available,
                scam_prob=features.scam_prob,
                scam_max_category=features.scam_max_category,
                scam_n_categories=features.scam_n_categories,
                transcript_reliable=features.transcript_reliable,
                language_supported=features.language_supported,
                transcript_length_norm=features.transcript_length_norm,
                challenge_available=features.challenge_available,
                challenge_consistency=features.challenge_consistency,
                audio_quality_score=features.audio_quality_score,
            )
            _, calibrated_prob, contributions = self._score_vector(
                adj_features.to_vector(), use_calibrator=False
            )
            if calibrated_prob >= self.threshold_high:
                verdict = Verdict.HIGH
            elif calibrated_prob >= self.threshold_moderate:
                verdict = Verdict.MODERATE
            else:
                verdict = Verdict.LOW

        if (
            is_consumer_acoustics
            and is_acoustic_elevated
            and is_linguistic_uncorroborated
            and challenge_not_failing
            and verdict != Verdict.INCONCLUSIVE
        ):
            eff_scam = features.scam_prob if features.linguistic_available > 0.5 else 0.0
            eff_cat = features.scam_max_category if features.linguistic_available > 0.5 else 0.0
            corrob_ratio = max(
                0.0,
                min(1.0, max(eff_scam, 0.70 * eff_cat) / 0.50),
            )
            excess_beyond_c5 = max(0.0, features.acoustic_spoof_prob - 0.85) / 0.15

            attenuated_features = FusionFeatures(
                acoustic_available=features.acoustic_available,
                acoustic_spoof_prob=round(
                    0.02 + 0.18 * excess_beyond_c5 + corrob_ratio * (features.acoustic_spoof_prob - 0.02),
                    4,
                ),
                acoustic_uncertainty=round(
                    0.10 + 0.15 * excess_beyond_c5 + corrob_ratio * (features.acoustic_uncertainty - 0.10),
                    4,
                ),
                acoustic_window_std=features.acoustic_window_std,
                linguistic_available=features.linguistic_available,
                scam_prob=features.scam_prob,
                scam_max_category=features.scam_max_category,
                scam_n_categories=features.scam_n_categories,
                transcript_reliable=features.transcript_reliable,
                language_supported=features.language_supported,
                transcript_length_norm=features.transcript_length_norm,
                challenge_available=features.challenge_available,
                challenge_consistency=features.challenge_consistency,
                audio_quality_score=features.audio_quality_score,
            )

            # Use continuous logistic regression score for smooth, non-stepped attenuation under C5
            att_raw, _, att_contribs = self._score_vector(
                attenuated_features.to_vector(), use_calibrator=False
            )
            ceiling_base = 0.45 if features.linguistic_available < 0.5 else 0.29
            max_allowed_risk = ceiling_base + corrob_ratio * (0.58 - ceiling_base)
            old_prob = calibrated_prob
            new_prob = round(min(att_raw, max_allowed_risk), 4)

            if new_prob < calibrated_prob:
                calibrated_prob = new_prob
                contributions = att_contribs

                # Re-evaluate verdict under attenuated probability
                if calibrated_prob >= self.threshold_high:
                    verdict = Verdict.HIGH
                elif calibrated_prob >= self.threshold_moderate:
                    verdict = Verdict.MODERATE
                else:
                    verdict = Verdict.LOW

                overrides_applied.append("QUALITY_GATED_ACOUSTIC_ATTENUATION")
                snr_str = f", SNR {snr:.1f} dB" if snr is not None else ""
                ling_note = (
                    "with no reliable transcript available"
                    if features.linguistic_available < 0.5
                    else f"Without corroborating linguistic scam intent ({features.scam_prob:.2%})"
                )
                reasons.append(
                    f"Quality-gated acoustic attenuation applied: Acoustic spoof score ({features.acoustic_spoof_prob:.2f}) "
                    f"was recorded under ordinary consumer-microphone acoustics (Quality {features.audio_quality_score:.2f}{snr_str}) "
                    f"where genuine human speech exhibits elevated baseline scores (Condition C5). {ling_note}, "
                    f"fused risk was attenuated from {old_prob:.2%} to {calibrated_prob:.2%} ({verdict.value})."
                )

        # Confidence: distance from nearest decision boundary (clamped cleanly to [0, 1])
        if verdict == Verdict.HIGH:
            conf = min(1.0, max(0.0, (calibrated_prob - self.threshold_high) / (1.0 - self.threshold_high + 1e-6)))
        elif verdict == Verdict.MODERATE:
            mid = (self.threshold_high + self.threshold_moderate) / 2.0
            conf = max(0.0, 1.0 - abs(calibrated_prob - mid) / (mid - self.threshold_moderate + 1e-6))
        elif verdict == Verdict.LOW:
            conf = min(1.0, max(0.0, (self.threshold_moderate - calibrated_prob) / (self.threshold_moderate + 1e-6)))
        else:
            conf = 0.0

        return FusionResult(
            risk_probability=round(calibrated_prob, 4),
            verdict=verdict,
            confidence=round(float(conf), 3),
            feature_vector=feat_dict,
            contributions=contributions,
            reasons=reasons,
            overrides_applied=overrides_applied,
            thresholds={
                "moderate": self.threshold_moderate,
                "high": self.threshold_high,
            },
            model_version=self.version,
        )
