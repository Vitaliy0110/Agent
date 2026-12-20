"""Tests for mesh/cli.py -- init/up/call quickstart commands."""

from __future__ import annotations

import ast
import json
from unittest.mock import AsyncMock, patch

from click.testing import CliRunner

from mesh.cli import main
from mesh.models import TaskResult, TaskStatus


class TestInit:
    def test_creates_file_with_capability_name(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(main, ["init", "hello agent"])
            assert result.exit_code == 0
            with open("hello_agent.py") as f:
                content = f.read()
            assert 'name="hello_agent"' in content
            assert "hello_agent.serve()" in content

    def test_refuses_to_overwrite_existing_file(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            runner.invoke(main, ["init", "dupe"])
            result = runner.invoke(main, ["init", "dupe"])
            assert result.exit_code != 0

    def test_scaffolded_file_compiles(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            runner.invoke(main, ["init", "compile_check"])
            with open("compile_check.py") as f:
                source = f.read()
            ast.parse(source)  # raises SyntaxError if invalid


class TestCall:
    def test_invalid_json_exits_2(self):
        runner = CliRunner()
        result = runner.invoke(main, ["call", "some_cap", "--input", "{not json"])
        assert result.exit_code == 2

    def test_happy_path_prints_output_and_exits_0(self):
        runner = CliRunner()
        fake_result = TaskResult(
            task_id="task-1",
            executor_id="agent-1",
            status=TaskStatus.COMPLETED,
            output={"answer": 42},
            execution_time_ms=123,
        )
        with patch("sdk.client.MeshClient.run", new=AsyncMock(return_value=fake_result)):
            result = runner.invoke(
                main, ["call", "some_cap", "--input", json.dumps({"x": 1})]
            )
        assert result.exit_code == 0
        assert "completed" in result.output
        assert "42" in result.output

    def test_failed_task_exits_nonzero(self):
        runner = CliRunner()
        fake_result = TaskResult(
            task_id="task-2",
            executor_id="agent-1",
            status=TaskStatus.FAILED,
            error="boom",
            execution_time_ms=10,
        )
        with patch("sdk.client.MeshClient.run", new=AsyncMock(return_value=fake_result)):
            result = runner.invoke(main, ["call", "some_cap", "--input", "{}"])
        assert result.exit_code != 0

    def test_run_call_error_exits_nonzero(self):
        runner = CliRunner()
        with patch(
            "sdk.client.MeshClient.run",
            new=AsyncMock(side_effect=RuntimeError("no agents found")),
        ):
            result = runner.invoke(main, ["call", "some_cap", "--input", "{}"])
        assert result.exit_code != 0


class TestUp:
    def test_up_launches_uvicorn_subprocess_with_expected_args(self):
        runner = CliRunner()
        with patch("mesh.cli.subprocess.Popen") as mock_popen:
            mock_proc = mock_popen.return_value
            mock_proc.wait.return_value = 0
            result = runner.invoke(main, ["up", "--no-dashboard", "--port", "9999"])
            assert result.exit_code == 0
            args, _ = mock_popen.call_args
            cmd = args[0]
            assert "uvicorn" in cmd
            assert "mesh.registry:app" in cmd
            assert "9999" in cmd
