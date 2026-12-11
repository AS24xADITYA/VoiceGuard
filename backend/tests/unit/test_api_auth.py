"""Unit and integration tests for auth routes and token lifecycle per 08 §2.

Verifies Phase 8 exit criteria:
  - Registration with Argon2id hashing and token issuance
  - Login failure is generic without disclosing email presence
  - Refresh token rotation
  - Replay defense: reuse of revoked token revokes user's token family
  - Protected /auth/me endpoint rejects unauthenticated requests
"""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.db.session import async_session_factory, init_db
from app.config import get_settings
from app.db.base import Base
from app.main import create_app


@pytest.fixture(autouse=True)
async def setup_test_db():
    settings = get_settings()
    # Use in-memory SQLite for tests
    settings.database_url = "sqlite+aiosqlite:///:memory:"
    engine = init_db(settings)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest.mark.asyncio
async def test_auth_registration_and_login():
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Register
        reg_res = await client.post(
            "/api/v1/auth/register",
            json={"email": "alice@example.com", "password": "SecurePassword123!", "display_name": "Alice"},
        )
        assert reg_res.status_code == 201
        data = reg_res.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["user"]["email"] == "alice@example.com"

        # 2. Duplicate registration rejected
        dup_res = await client.post(
            "/api/v1/auth/register",
            json={"email": "alice@example.com", "password": "AnotherPassword123!"},
        )
        assert dup_res.status_code == 409

        # 3. Bad login
        bad_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "WrongPassword!"},
        )
        assert bad_login.status_code == 401

        # 4. Successful login
        good_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "SecurePassword123!"},
        )
        assert good_login.status_code == 200
        token = good_login.json()["access_token"]

        # 5. /auth/me
        me_res = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me_res.status_code == 200
        assert me_res.json()["email"] == "alice@example.com"


@pytest.mark.asyncio
async def test_refresh_token_rotation_and_family_revocation():
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Register
        reg_res = await client.post(
            "/api/v1/auth/register",
            json={"email": "bob@example.com", "password": "Password12345!"},
        )
        refresh_1 = reg_res.json()["refresh_token"]

        # 1. Rotate refresh_1 -> issues refresh_2
        ref_res_1 = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_1})
        assert ref_res_1.status_code == 200
        refresh_2 = ref_res_1.json()["refresh_token"]
        assert refresh_1 != refresh_2

        # 2. Replay attack: attempt to reuse refresh_1 (already rotated)
        replay_res = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_1})
        assert replay_res.status_code == 401
        assert "Token reuse detected" in replay_res.json()["error"]["message"]

        # 3. Because of family revocation, refresh_2 should now also be invalidated!
        ref_res_2 = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_2})
        assert ref_res_2.status_code == 401


@pytest.mark.asyncio
async def test_auth_validation_security_and_logout():
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Multipart form-data sent to JSON login endpoint must return 400 (not 500 bytes error)
        secret_pw = "MySecretMultipartPw123!"
        bad_ct = await client.post(
            "/api/v1/auth/login",
            data={"username": "alice@example.com", "password": secret_pw},
        )
        assert bad_ct.status_code == 400
        bad_body = bad_ct.json()
        assert bad_body["error"]["code"] == "VALIDATION_ERROR"
        assert secret_pw not in bad_ct.text

        # 2. Password policy bounds (min 10, max 128) must be enforced without echoing input
        short_pw = "Short123!"
        short_res = await client.post(
            "/api/v1/auth/register",
            json={"email": "carol@example.com", "password": short_pw},
        )
        assert short_res.status_code == 400
        assert short_pw not in short_res.text

        long_pw = "A" * 129
        long_res = await client.post(
            "/api/v1/auth/register",
            json={"email": "carol@example.com", "password": long_pw},
        )
        assert long_res.status_code == 400
        assert long_pw not in long_res.text

        # 3. Register + logout must revoke refresh token server-side
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "carol@example.com", "password": "ValidPassword123!"},
        )
        assert reg.status_code == 201
        refresh_tok = reg.json()["refresh_token"]

        logout_res = await client.post("/api/v1/auth/logout", json={"refresh_token": refresh_tok})
        assert logout_res.status_code == 204

        post_logout_ref = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": refresh_tok}
        )
        assert post_logout_ref.status_code == 401

        # 4. Expired access token must return 401 (never unhandled 500) on both /auth/me and /analyses
        from datetime import UTC, datetime, timedelta
        from jose import jwt as jose_jwt

        settings = get_settings()
        expired_jwt = jose_jwt.encode(
            {
                "type": "access",
                "sub": reg.json()["user"]["id"],
                "exp": datetime.now(UTC) - timedelta(minutes=5),
            },
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
        me_exp = await client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_jwt}"}
        )
        assert me_exp.status_code == 401
        ana_exp = await client.post(
            "/api/v1/analyses",
            headers={"Authorization": f"Bearer {expired_jwt}"},
        )
        assert ana_exp.status_code == 401
