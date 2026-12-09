"""Unit tests for models.db foundation (settings, session, URIs)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from sqlalchemy import MetaData, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool, StaticPool
from sqlmodel import Field, Session, SQLModel, select

from models.db.session import (
    create_db_engine,
    get_engine,
    get_session,
    init_db,
    reset_engine,
)
from models.db.settings import (
    ENV_CONFIG_PATH,
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    default_config_path,
    load_database_settings,
)
from models.db.uris import normalize_uri

_PROBE_METADATA = MetaData()


class _ProbeRow(SQLModel, table=True):
    """Minimal table used only in foundation tests (isolated metadata)."""

    __tablename__ = "db_foundation_probe"
    metadata = _PROBE_METADATA
    id: int | None = Field(default=None, primary_key=True)
    name: str


@pytest.fixture(autouse=True)
def _reset_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ignore repo-root ``.env`` unless a test explicitly re-enables dotenv.
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    reset_engine()
    yield
    reset_engine()


def test_normalize_uri_absolute_path(tmp_path: Path) -> None:
    target = tmp_path / "data" / "root"
    target.mkdir(parents=True)
    assert normalize_uri(str(target)) == str(target.resolve())


def test_normalize_uri_relative_against_base(tmp_path: Path) -> None:
    (tmp_path / "datasets").mkdir()
    got = normalize_uri("datasets", base=tmp_path)
    assert got == str((tmp_path / "datasets").resolve())


def test_normalize_uri_file_scheme(tmp_path: Path) -> None:
    target = (tmp_path / "weights.pt").resolve()
    target.write_bytes(b"x")
    got = normalize_uri(target.as_uri())
    assert got == str(target)
    assert Path(got).exists()


def test_normalize_uri_keeps_non_file_scheme() -> None:
    uri = "s3://bucket/models/best.pt"
    assert normalize_uri(uri) == uri


def test_normalize_uri_rejects_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        normalize_uri("  ")


def test_normalize_uri_rejects_none() -> None:
    with pytest.raises(ValueError, match="required"):
        normalize_uri(None)  # type: ignore[arg-type]


def test_normalize_uri_file_with_remote_netloc() -> None:
    uri = "file://remotehost/models/w.pt"
    assert normalize_uri(uri) == uri


def test_normalize_uri_remote_file_keeps_query() -> None:
    uri = "file://remotehost/models/w.pt?token=secret"
    assert normalize_uri(uri) == uri


def test_load_settings_from_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "enabled": True,
                "url": "sqlite:///:memory:",
                "pool_size": 3,
                "max_overflow": 1,
                "pool_pre_ping": True,
                "connect_timeout_s": 2,
            }
        )
    )
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))

    settings = load_database_settings()
    assert settings.enabled is True
    assert settings.url == "sqlite:///:memory:"
    assert settings.pool_size == 3
    assert settings.max_overflow == 1
    assert settings.pool_pre_ping is True
    assert settings.connect_timeout_s == 2
    assert settings.is_sqlite is True


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"enabled": True, "url": "sqlite:///:memory:"}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{tmp_path / 'override.db'}")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")

    settings = load_database_settings()
    assert settings.enabled is False
    assert settings.url.endswith("override.db") or "override.db" in settings.url


def test_dotenv_fills_unset_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": True}))
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        f"{ENV_DATABASE_URL}=sqlite:///{tmp_path / 'from_dotenv.db'}\n"
        f"{ENV_DATABASE_ENABLED}=false\n"
    )
    monkeypatch.setenv(ENV_LOAD_DOTENV, "true")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)
    monkeypatch.setattr(
        "models.db.settings._repo_root",
        lambda: tmp_path,
    )

    settings = load_database_settings()
    assert settings.enabled is False
    assert "from_dotenv.db" in settings.url


def test_dotenv_does_not_override_existing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": True}))
    (tmp_path / ".env").write_text(
        f"{ENV_DATABASE_URL}=sqlite:///{tmp_path / 'from_dotenv.db'}\n"
    )
    monkeypatch.setenv(ENV_LOAD_DOTENV, "true")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{tmp_path / 'from_env.db'}")
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)
    monkeypatch.setattr("models.db.settings._repo_root", lambda: tmp_path)

    settings = load_database_settings()
    assert "from_env.db" in settings.url


def test_create_engine_sqlite_memory_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": True}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)

    settings = load_database_settings()
    engine = create_db_engine(settings)
    assert isinstance(engine, Engine)
    assert isinstance(engine.pool, StaticPool)
    assert engine.pool._pre_ping is False  # noqa: SLF001


def test_create_engine_sqlite_file_uses_null_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "nested" / "catalog.db"
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)

    settings = load_database_settings()
    engine = create_db_engine(settings)
    assert isinstance(engine.pool, NullPool)
    assert db_path.parent.is_dir()
    engine.dispose()


def test_create_engine_postgres_pool_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "url": "postgresql+psycopg://mlops:mlops@localhost:5432/mlops",
                "pool_size": 7,
                "max_overflow": 2,
                "pool_pre_ping": True,
                "connect_timeout_s": 4,
                "enabled": True,
            }
        )
    )
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)

    settings = load_database_settings()
    engine = create_db_engine(settings)
    assert engine.pool.size() == 7  # type: ignore[attr-defined]
    assert engine.pool._pre_ping is True  # noqa: SLF001
    assert engine.pool._max_overflow == 2  # noqa: SLF001
    engine.dispose()


def test_init_db_and_session_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "catalog.db"
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)

    settings = load_database_settings()
    engine = init_db(settings)
    # Probe uses isolated metadata so init_db (app metadata) does not create it.
    assert "db_foundation_probe" not in inspect(engine).get_table_names()
    _PROBE_METADATA.create_all(engine)
    assert "db_foundation_probe" in inspect(engine).get_table_names()

    with get_session(engine=engine) as session:
        session.add(_ProbeRow(name="alpha"))
        session.commit()

    with Session(engine) as session:
        rows = session.exec(select(_ProbeRow)).all()
        assert len(rows) == 1
        assert rows[0].name == "alpha"


def test_probe_not_on_app_metadata() -> None:
    from models.db.base import metadata as app_metadata

    assert "db_foundation_probe" not in app_metadata.tables


def test_get_engine_caches_and_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": True}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)

    settings = load_database_settings()
    first = get_engine(settings)
    second = get_engine(settings)
    assert first is second
    third = get_engine(settings, refresh=True)
    assert third is not first


def test_get_engine_rebuilds_on_url_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_a = tmp_path / "a.yml"
    cfg_b = tmp_path / "b.yml"
    cfg_a.write_text(
        yaml.safe_dump({"url": f"sqlite:///{tmp_path / 'a.db'}", "enabled": True})
    )
    cfg_b.write_text(
        yaml.safe_dump({"url": f"sqlite:///{tmp_path / 'b.db'}", "enabled": True})
    )
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)

    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg_a))
    settings_a = load_database_settings()
    first = get_engine(settings_a)

    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg_b))
    settings_b = load_database_settings()
    second = get_engine(settings_b)
    assert second is not first
    assert "b.db" in str(second.url)


def test_cli_init_skips_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from models.db.__main__ import main

    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": False}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)

    assert main([]) == 0
    err = capsys.readouterr().err
    assert "skipping init" in err


def test_cli_init_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from models.db.__main__ import main

    db_path = tmp_path / "cli.db"
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)

    assert main(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "Initialized catalog schema" in out
    assert "mlops:mlops" not in out


def test_cli_redacts_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from models.db.__main__ import main

    cfg = tmp_path / "database.yml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "url": "postgresql+psycopg://mlops:secretpass@localhost:5432/mlops",
                "enabled": True,
            }
        )
    )
    # Avoid actually connecting: patch init_db.
    monkeypatch.setattr("models.db.__main__.init_db", lambda settings: None)
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)

    assert main(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "secretpass" not in out
    assert "***" in out or "mlops@" in out


def test_compose_yaml_valid() -> None:
    root = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / "docker-compose.yml").read_text())
    assert "services" in compose
    assert "postgres" in compose["services"]
    assert compose["services"]["postgres"]["image"] == "postgres:16"
    assert "pgdata" in compose.get("volumes", {})


def test_default_config_path_points_at_repo_yaml() -> None:
    path = default_config_path()
    assert path.name == "database.yml"
    assert path.exists()


def test_load_settings_explicit_relative_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": "yes"}))
    monkeypatch.delenv(ENV_CONFIG_PATH, raising=False)
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)
    monkeypatch.setattr("models.db.settings._repo_root", lambda: tmp_path)

    settings = load_database_settings("database.yml")
    assert settings.enabled is True
    assert settings.url == "sqlite:///:memory:"


def test_load_settings_missing_explicit_config_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing.yml"
    monkeypatch.delenv(ENV_CONFIG_PATH, raising=False)
    with pytest.raises(FileNotFoundError, match="not found"):
        load_database_settings(missing)


def test_load_settings_missing_env_config_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_CONFIG_PATH, str(tmp_path / "nope.yml"))
    with pytest.raises(FileNotFoundError, match="not found"):
        load_database_settings()


def test_load_settings_invalid_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"enabled": "maybe", "url": "sqlite:///:memory:"}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_ENABLED, raising=False)

    with pytest.raises(ValueError, match="Invalid boolean"):
        load_database_settings()


def test_load_settings_rejects_non_mapping_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text("- not a mapping\n")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))

    with pytest.raises(ValueError, match="mapping"):
        load_database_settings()


def test_load_settings_absolutizes_relative_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///rel.db", "enabled": True}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)
    monkeypatch.setattr("models.db.settings._repo_root", lambda: tmp_path)

    settings = load_database_settings()
    assert settings.url.startswith("sqlite:///")
    assert Path(settings.url.removeprefix("sqlite:///")).is_absolute()


def test_load_settings_keeps_absolute_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    abs_db = (tmp_path / "abs.db").resolve()
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{abs_db}", "enabled": True}))
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.delenv(ENV_DATABASE_URL, raising=False)

    settings = load_database_settings()
    assert settings.url == f"sqlite:///{abs_db}"
