"""Tests for API smoke and demo scripts."""

from __future__ import annotations

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON = str(PROJECT_ROOT / ".venv" / "bin" / "python")


def _run_script(name: str) -> subprocess.CompletedProcess[str]:
    """Run a script under scripts/ and return the completed process."""
    script = PROJECT_ROOT / "scripts" / name
    return subprocess.run(
        [PYTHON, str(script)],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=30,
    )


class TestSmokeImport:
    """Tests for scripts/smoke_import.py."""

    def test_exits_zero(self):
        result = _run_script("smoke_import.py")
        assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"

    def test_reports_all_modules(self):
        result = _run_script("smoke_import.py")
        assert "OK" in result.stdout
        assert "imported successfully" in result.stdout

    def test_script_is_importable(self):
        """The script module itself can be imported without side effects."""
        import importlib
        spec = importlib.util.spec_from_file_location(
            "smoke_import",
            str(PROJECT_ROOT / "scripts" / "smoke_import.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "main")
        assert hasattr(mod, "MODULES")
        assert len(mod.MODULES) > 0


class TestSmokeApi:
    """Tests for scripts/smoke_api.py."""

    def test_exits_zero(self):
        result = _run_script("smoke_api.py")
        assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"

    def test_checks_health_endpoint(self):
        result = _run_script("smoke_api.py")
        assert "Health endpoint" in result.stdout

    def test_checks_root_endpoint(self):
        result = _run_script("smoke_api.py")
        assert "Root endpoint" in result.stdout

    def test_checks_query_endpoint(self):
        result = _run_script("smoke_api.py")
        assert "Query endpoint" in result.stdout

    def test_checks_query_validation(self):
        result = _run_script("smoke_api.py")
        assert "Query validation" in result.stdout

    def test_all_checks_pass(self):
        result = _run_script("smoke_api.py")
        assert "FAIL" not in result.stdout.split("\n")[-1] or "OK" in result.stdout
        # Every individual check should pass
        lines = result.stdout.strip().split("\n")
        check_lines = [ln for ln in lines if "[FAIL]" in ln]
        assert len(check_lines) == 0, f"Failed checks: {check_lines}"

    def test_script_is_importable(self):
        """The script module itself can be imported without side effects."""
        import importlib
        spec = importlib.util.spec_from_file_location(
            "smoke_api",
            str(PROJECT_ROOT / "scripts" / "smoke_api.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "main")


class TestScriptsOfflineGuarantee:
    """Verify scripts don't make live provider calls."""

    def test_smoke_import_no_provider_env(self):
        """Import smoke runs without any provider API keys in env."""
        import os
        env = {k: v for k, v in os.environ.items()
               if not any(p in k.upper() for p in ("OPENAI", "ANTHROPIC", "OPENROUTER"))}
        env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex-pycache"
        result = subprocess.run(
            [PYTHON, str(PROJECT_ROOT / "scripts" / "smoke_import.py")],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            env=env,
            timeout=30,
        )
        assert result.returncode == 0

    def test_smoke_api_no_provider_env(self):
        """API smoke runs without any provider API keys in env."""
        import os
        env = {k: v for k, v in os.environ.items()
               if not any(p in k.upper() for p in ("OPENAI", "ANTHROPIC", "OPENROUTER"))}
        env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex-pycache"
        result = subprocess.run(
            [PYTHON, str(PROJECT_ROOT / "scripts" / "smoke_api.py")],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            env=env,
            timeout=30,
        )
        assert result.returncode == 0
