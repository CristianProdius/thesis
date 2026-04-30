"""Tests for the reproducible research environment (RH-001).

Proves that:
- All required Makefile targets exist.
- verify-research does not depend on live provider credentials.
- Dockerfile and devcontainer exist with correct structure.
- No live provider flags are present in offline targets.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAKEFILE = PROJECT_ROOT / "Makefile"
DOCKERFILE = PROJECT_ROOT / "Dockerfile"
DEVCONTAINER = PROJECT_ROOT / ".devcontainer" / "devcontainer.json"
REPRO_DOC = PROJECT_ROOT / "docs" / "reproducibility.md"


class TestMakefileTargets:
    """Verify all required Makefile targets exist."""

    REQUIRED_TARGETS = [
        "setup",
        "test",
        "lint",
        "compile",
        "eval-offline",
        "sample-evidence",
        "verify-research",
    ]

    def test_makefile_exists(self):
        assert MAKEFILE.is_file(), "Makefile must exist at project root"

    def test_required_targets_declared(self):
        content = MAKEFILE.read_text()
        for target in self.REQUIRED_TARGETS:
            assert f"{target}:" in content or f"{target} " in content, (
                f"Makefile must declare target '{target}'"
            )

    def test_verify_research_depends_on_offline_targets(self):
        content = MAKEFILE.read_text()
        # verify-research should depend on test, lint, compile, eval-offline, sample-evidence
        for line in content.splitlines():
            if line.startswith("verify-research:"):
                deps = line.split(":", 1)[1]
                for dep in ["test", "lint", "compile", "eval-offline", "sample-evidence"]:
                    assert dep in deps, (
                        f"verify-research must depend on '{dep}'"
                    )
                break
        else:
            raise AssertionError("verify-research target not found in Makefile")

    def test_no_live_flags_in_offline_targets(self):
        """Offline targets must not contain --live, --provider, or API key refs."""
        content = MAKEFILE.read_text()
        live_markers = ["--live", "--provider", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
        # Extract lines for offline-relevant targets
        offline_targets = {"test:", "lint:", "compile:", "eval-offline:", "sample-evidence:",
                           "verify-research:"}
        in_target = False
        for line in content.splitlines():
            stripped = line.strip()
            # Detect target header
            if any(stripped.startswith(t) for t in offline_targets):
                in_target = True
                continue
            # End of target: non-indented line that isn't empty
            if in_target and stripped and not line.startswith("\t"):
                in_target = False
                continue
            if in_target:
                for marker in live_markers:
                    assert marker not in line, (
                        f"Offline target contains live marker '{marker}': {line.strip()}"
                    )

    def test_make_help_runs(self):
        """make help should exit 0 and list targets."""
        result = subprocess.run(
            ["make", "help"],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            timeout=10,
        )
        assert result.returncode == 0
        assert "verify-research" in result.stdout


class TestDockerfile:
    """Verify Dockerfile structure."""

    def test_dockerfile_exists(self):
        assert DOCKERFILE.is_file(), "Dockerfile must exist at project root"

    def test_no_live_credentials(self):
        content = DOCKERFILE.read_text()
        # Must not contain actual API keys
        assert "sk-" not in content, "Dockerfile must not contain API key values"
        # Must explicitly blank provider keys
        assert 'OPENAI_API_KEY=""' in content
        assert 'ANTHROPIC_API_KEY=""' in content

    def test_uses_python_base(self):
        content = DOCKERFILE.read_text()
        assert "python:" in content.lower(), "Dockerfile should use a Python base image"

    def test_default_cmd_is_verify(self):
        content = DOCKERFILE.read_text()
        assert "verify-research" in content, (
            "Dockerfile CMD should default to verify-research"
        )


class TestDevcontainer:
    """Verify devcontainer configuration."""

    def test_devcontainer_exists(self):
        assert DEVCONTAINER.is_file(), "devcontainer.json must exist"

    def test_valid_json(self):
        config = json.loads(DEVCONTAINER.read_text())
        assert "name" in config
        assert "build" in config or "image" in config

    def test_blanks_provider_keys(self):
        config = json.loads(DEVCONTAINER.read_text())
        env = config.get("remoteEnv", {})
        for key in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]:
            assert env.get(key) == "", (
                f"devcontainer must blank {key} in remoteEnv"
            )


class TestReproducibilityDoc:
    """Verify documentation exists and covers required topics."""

    def test_doc_exists(self):
        assert REPRO_DOC.is_file(), "docs/reproducibility.md must exist"

    def test_covers_required_topics(self):
        content = REPRO_DOC.read_text().lower()
        for topic in ["docker", "clone", "make setup", "make verify-research",
                       "environment variable", "offline"]:
            assert topic in content, (
                f"reproducibility.md must cover '{topic}'"
            )
