from pathlib import Path

import pytest
import yaml

from fragaria.core import load_config
from fragaria.core import core as core_module


PACKAGED_CONFIG = Path(core_module.__file__).resolve().parent / "config.yaml"


def write_config(path, api_key):
    path.write_text(yaml.safe_dump({
        "llm_provider": "openai",
        "openai_api_key": api_key,
    }))


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FRAGARIA_CONFIG", raising=False)
    return tmp_path


def test_cwd_config_wins_over_packaged_default(isolated_cwd):
    write_config(isolated_cwd / "config.yaml", "cwd-key")

    config = load_config()

    assert config["openai_api_key"] == "cwd-key"


def test_packaged_default_used_when_cwd_has_no_config(isolated_cwd):
    packaged = yaml.safe_load(PACKAGED_CONFIG.read_text())

    config = load_config()

    assert config == packaged


def test_cwd_config_directory_does_not_shadow_packaged_default(isolated_cwd):
    (isolated_cwd / "config.yaml").mkdir()
    packaged = yaml.safe_load(PACKAGED_CONFIG.read_text())

    config = load_config()

    assert config == packaged


def test_empty_fragaria_config_counts_as_unset(isolated_cwd, monkeypatch):
    write_config(isolated_cwd / "config.yaml", "cwd-key")
    monkeypatch.setenv("FRAGARIA_CONFIG", "")

    config = load_config()

    assert config["openai_api_key"] == "cwd-key"


def test_fragaria_config_env_wins_over_cwd(isolated_cwd, monkeypatch):
    write_config(isolated_cwd / "config.yaml", "cwd-key")
    env_path = isolated_cwd / "from-env.yaml"
    write_config(env_path, "env-key")
    monkeypatch.setenv("FRAGARIA_CONFIG", str(env_path))

    config = load_config()

    assert config["openai_api_key"] == "env-key"


def test_explicit_path_wins_over_env_and_cwd(isolated_cwd, monkeypatch):
    write_config(isolated_cwd / "config.yaml", "cwd-key")
    env_path = isolated_cwd / "from-env.yaml"
    write_config(env_path, "env-key")
    explicit = isolated_cwd / "explicit.yaml"
    write_config(explicit, "explicit-key")
    monkeypatch.setenv("FRAGARIA_CONFIG", str(env_path))

    config = load_config(str(explicit))

    assert config["openai_api_key"] == "explicit-key"


def test_missing_explicit_path_raises_and_lists_that_path(isolated_cwd):
    write_config(isolated_cwd / "config.yaml", "cwd-key")
    missing = isolated_cwd / "missing-explicit.yaml"

    with pytest.raises(FileNotFoundError) as exc:
        load_config(str(missing))

    assert str(missing) in str(exc.value)


def test_missing_explicit_path_object_raises_file_not_found(isolated_cwd):
    missing = Path("missing.yaml")

    with pytest.raises(FileNotFoundError) as exc:
        load_config(missing)

    assert "missing.yaml" in str(exc.value)


def test_missing_explicit_path_does_not_fall_back_to_fragaria_config(
    isolated_cwd, monkeypatch
):
    env_path = isolated_cwd / "from-env.yaml"
    write_config(env_path, "env-key")
    monkeypatch.setenv("FRAGARIA_CONFIG", str(env_path))
    missing = isolated_cwd / "missing-explicit.yaml"

    with pytest.raises(FileNotFoundError) as exc:
        load_config(str(missing))

    assert str(missing) in str(exc.value)


def test_missing_fragaria_config_raises_instead_of_falling_back(
    isolated_cwd, monkeypatch
):
    write_config(isolated_cwd / "config.yaml", "cwd-key")
    missing = isolated_cwd / "missing-env.yaml"
    monkeypatch.setenv("FRAGARIA_CONFIG", str(missing))

    with pytest.raises(FileNotFoundError) as exc:
        load_config()

    assert str(missing) in str(exc.value)


def test_missing_config_error_lists_tried_paths(isolated_cwd, monkeypatch, tmp_path):
    fake_package = tmp_path / "fake-package"
    fake_package.mkdir()
    monkeypatch.setattr(core_module, "__file__", str(fake_package / "core.py"))
    cwd_config = isolated_cwd / "config.yaml"
    package_config = fake_package / "config.yaml"

    with pytest.raises(FileNotFoundError) as exc:
        load_config()

    message = str(exc.value)
    assert str(cwd_config) in message
    assert str(package_config) in message
