import pytest

from app.config import Settings


def test_blank_env_values_are_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("CORS_ORIGINS", "http://a.test, http://b.test")
    settings = Settings(_env_file=None)
    assert settings.openai_base_url is None
    assert settings.cors_origins == ["http://a.test", "http://b.test"]
