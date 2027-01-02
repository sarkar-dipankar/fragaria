import pytest
import yaml

from fragaria import FragariaCore


@pytest.fixture
def core(tmp_path):
    config = {
        "llm_provider": "openai",
        "openai_api_key": "test",
        "model_config": {"openai": {
            name: name for name in
            ("classify", "generate", "analyze", "combine", "evaluate", "adapt")
        }},
        "database": {"path": str(tmp_path / "paths.db")},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    instance = FragariaCore(str(path))
    yield instance
    instance.client.close()
