"""API integration tests for challenge issuance, response verification, and artifact storage."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import get_settings
from app.db.base import Base
from app.db.models import Analysis
from app.db.session import async_session_factory, init_db
from app.main import create_app
from app.services.storage import get_storage
from tests.fixtures.audio_fixtures import create_synthetic_audio, write_wav_file


@pytest.fixture(autouse=True)
async def setup_challenge_test_db(tmp_path: Path):
    settings = get_settings()
    settings.database_url = "sqlite+aiosqlite:///:memory:"
    settings.storage_local_root = str(tmp_path / "artifacts")
    engine = init_db(settings)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest.mark.asyncio
async def test_challenge_issue_and_respond_flow(tmp_path: Path, monkeypatch):
    """Verify /analyses/{id}/challenges and /challenges/{id}/respond end-to-end."""
    from ai.registry import get_registry

    app = create_app()
    storage = get_storage()

    # Prepare canonical baseline WAV in storage
    base_wav = tmp_path / "base.wav"
    write_wav_file(base_wav, create_synthetic_audio(duration_s=3.0, sr=16000, frequencies=(200.0,)))
    storage.put("analyses/chal_ana_1/canonical.wav", base_wav.read_bytes(), content_type="audio/wav")

    # Seed analysis record
    async with async_session_factory() as db:
        ana = Analysis(
            id="chal_ana_1",
            user_id=None,
            status="COMPLETE",
            audio_sha256="sha_chal_1",
            duration_seconds=3.0,
            file_size_bytes=96000,
            verdict="MODERATE",
            risk_probability=0.52,
            quality={
                "duration_s": 3.0,
                "speech_ratio": 0.85,
                "snr_estimate_db": 22.0,
                "clipping_ratio": 0.0,
                "dc_offset": 0.0,
                "passed": True,
                "failures": [],
            },
            fusion_result={
                "verdict": "MODERATE",
                "risk_probability": 0.52,
                "feature_vector": {
                    "acoustic_available": 1.0,
                    "acoustic_spoof_prob": 0.52,
                    "acoustic_uncertainty": 0.8,
                    "acoustic_window_std": 0.05,
                    "linguistic_available": 1.0,
                    "scam_prob": 0.1,
                    "scam_max_category": 0.05,
                    "scam_n_categories": 0.0,
                    "transcript_reliable": 1.0,
                    "language_supported": 1.0,
                    "transcript_length_norm": 0.4,
                    "challenge_available": 0.0,
                    "challenge_consistency": 0.0,
                    "audio_quality_score": 0.85,
                },
            },
        )
        db.add(ana)
        await db.commit()

    # Mock registry fuser and transcriber so test runs fast without loading full models
    registry = get_registry()

    class _DummyTranscriber:
        def transcribe(self, _path):
            return SimpleNamespace(text="Bright blue skies brought warm gentle rain")

    class _DummyFuser:
        def fuse(self, features, quality=None):
            from ai.base import FusionResult, Verdict

            return FusionResult(
                risk_probability=0.22,
                verdict=Verdict.LOW,
                confidence=0.27,
                feature_vector={},
                contributions=[{"feature": "challenge_consistency", "value": features.challenge_consistency, "contribution": -0.3}],
                reasons=["Updated with challenge response"],
                overrides_applied=[],
                thresholds={"moderate": 0.30, "high": 0.65},
                model_version="test-fuser",
            )

    monkeypatch.setattr(registry, "get_transcriber", lambda: _DummyTranscriber())
    monkeypatch.setattr(registry, "get_fuser", lambda: _DummyFuser())

    resp_wav = tmp_path / "resp.wav"
    write_wav_file(resp_wav, create_synthetic_audio(duration_s=3.0, sr=16000, frequencies=(280.0,)))

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Issue challenge via FormData (matches frontend endpoints.ts)
        issue_res = await client.post(
            "/api/v1/analyses/chal_ana_1/challenges",
            data={"challenge_type": "PITCH_UP"},
        )
        assert issue_res.status_code == 201, issue_res.text
        issue_data = issue_res.json()
        assert issue_data["challenge_type"] == "PITCH_UP"
        challenge_id = issue_data["id"]

        # Make expected phrase match mocked transcriber output
        async with async_session_factory() as db:
            from app.db.models import Challenge

            c_row = await db.get(Challenge, challenge_id)
            c_row.expected_phrase = "Bright blue skies brought warm gentle rain"
            await db.commit()

        # 2. Respond to challenge with multipart field 'file'
        with open(resp_wav, "rb") as f:
            resp = await client.post(
                f"/api/v1/challenges/{challenge_id}/respond",
                files={"file": ("challenge_response.wav", f, "audio/wav")},
            )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["challenge_id"] == challenge_id
        assert body["passed"] is True
        assert body["compliance"]["matched"] is True
        assert body["re_fused"] is True
        assert body["new_verdict"] == "LOW"
        assert body["new_risk_probability"] == 0.22


@pytest.mark.asyncio
async def test_analysis_service_stores_spectrogram_heatmap_and_overlay(tmp_path: Path, monkeypatch):
    """Verify process_analysis_background persists spectrogram, heatmap, and overlay artifacts."""
    from ai.base import AcousticResult, AudioMeta, ExplanationResult, FusionResult, PipelineResult, QualityReport, Verdict
    from app.db.models import Artifact
    from app.services.analysis_service import process_analysis_background
    from sqlalchemy import select

    # Prepare dummy files returned by mocked pipeline
    canon = tmp_path / "canon.wav"
    spec_png = tmp_path / "w0_spectrogram.png"
    heat_png = tmp_path / "w0_heatmap.png"
    over_png = tmp_path / "w0_overlay.png"
    for p, content in [(canon, b"RIFF0000WAVE"), (spec_png, b"PNG_SPEC"), (heat_png, b"PNG_HEAT"), (over_png, b"PNG_OVER")]:
        p.write_bytes(content)

    upload_tmp = tmp_path / "upload.wav"
    upload_tmp.write_bytes(b"RIFF0000WAVE")

    async with async_session_factory() as db:
        db.add(Analysis(
            id="art_test_1",
            user_id=None,
            status="QUEUED",
            audio_sha256="sha_art_1",
            duration_seconds=4.0,
            file_size_bytes=12,
        ))
        await db.commit()

    fake_result = PipelineResult(
        audio_meta=AudioMeta(canonical_path=canon, original_path=upload_tmp, sha256="sha_art_1", duration_seconds=4.0, sample_rate=16000, n_samples=64000, file_size_bytes=12),
        quality=QualityReport(duration_s=4.0, speech_ratio=0.9, snr_estimate_db=25.0, clipping_ratio=0.0, dc_offset=0.0, passed=True, failures=[]),
        acoustic=AcousticResult(spoof_probability=0.1, predicted_class=0, window_scores=[0.1], window_times=[(0.0, 4.0)], aggregation={}, uncertainty=0.2, window_std=0.0, is_borderline=False, n_windows_scored=1, n_windows_discarded=0, spectrogram_path=tmp_path / "missing.png", model_version="v1", inference_ms=10),
        transcript=None,
        scam=None,
        challenge=None,
        fusion=FusionResult(risk_probability=0.1, verdict=Verdict.LOW, confidence=0.8, feature_vector={}, contributions=[], reasons=[], overrides_applied=[], thresholds={}, model_version="v1"),
        explanation=ExplanationResult(
            method="grad-cam",
            target_layer="conv_head",
            target_class=0,
            windows=[{
                "window_index": 0,
                "t_start_s": 0.0,
                "t_end_s": 4.0,
                "spectrogram_path": str(spec_png),
                "heatmap_path": str(heat_png),
                "overlay_path": str(over_png),
            }],
            axis_extents={},
            disclaimer="test",
        ),
        stage_timings_ms={},
        model_versions={},
        degraded_branches=[],
    )

    async def _fake_run_pipeline(_path, context=None):
        return fake_result

    monkeypatch.setattr("app.services.analysis_service.run_pipeline", _fake_run_pipeline)

    await process_analysis_background("art_test_1", upload_tmp, auto_challenge=False)

    async with async_session_factory() as db:
        rows = (await db.execute(select(Artifact).where(Artifact.analysis_id == "art_test_1"))).scalars().all()
        kinds = {r.kind for r in rows}
        assert kinds == {"canonical_audio", "spectrogram", "gradcam_heatmap", "gradcam_overlay"}
        storage = get_storage()
        for r in rows:
            assert storage.exists(r.storage_key)
