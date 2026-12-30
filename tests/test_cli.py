import json
import sys
from io import StringIO
from unittest.mock import AsyncMock

import pytest

from fragaria import cli


def test_no_input_exits_with_error(monkeypatch, capsys):
    analyze = AsyncMock()
    monkeypatch.setattr(cli, "analyze_problem", analyze)
    monkeypatch.setattr(sys, "argv", ["fragaria"])
    monkeypatch.setattr(sys, "stdin", StringIO(""))

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 1
    assert "No input provided" in capsys.readouterr().err
    analyze.assert_not_called()


def test_json_output(monkeypatch, capsys):
    result = {"result": "An answer", "scores": {"decompose": 8.0}}
    analyze = AsyncMock(return_value=result)
    monkeypatch.setattr(cli, "analyze_problem", analyze)
    monkeypatch.setattr(sys, "argv", ["fragaria", "A question", "-o", "json"])

    cli.main()

    assert json.loads(capsys.readouterr().out) == result
    analyze.assert_awaited_once_with("A question", "")
