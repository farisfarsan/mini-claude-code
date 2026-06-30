"""Day 12 — failure-scenario tests.

These don't test the happy path; they test what happens when things break:
the model API rate-limits us, a bash command hangs, Docker isn't installed, or
the agent is killed mid-command. Each maps to a real failure mode the agent
must survive without crashing or leaking resources.
"""

import subprocess

import httpx
import pytest
from openai import RateLimitError

import agent_cli.tools as tools
from agent_cli.retry import call_with_retries


def _rate_limit_error() -> RateLimitError:
    """Build a real openai.RateLimitError (it needs an httpx response)."""
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return RateLimitError("rate limited", response=response, body=None)


class TestApiRetry:
    def test_retries_then_succeeds(self):
        """A transient rate-limit is retried and the eventual success returns."""
        calls = {"n": 0}
        slept = []

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise _rate_limit_error()
            return "ok"

        result = call_with_retries(flaky, sleep=slept.append)
        assert result == "ok"
        assert calls["n"] == 2          # failed once, succeeded on retry
        assert slept == [1.0]           # backed off once before the retry

    def test_gives_up_after_max_attempts(self):
        """Persistent failures stop after the budget and re-raise the error."""
        calls = {"n": 0}
        slept = []

        class Boom(Exception):
            pass

        def always_fails():
            calls["n"] += 1
            raise Boom()

        with pytest.raises(Boom):
            call_with_retries(
                always_fails, retryable=(Boom,), max_attempts=3, sleep=slept.append
            )
        assert calls["n"] == 3          # 1 initial + 2 retries
        assert slept == [1.0, 2.0]      # exponential backoff between tries

    def test_non_retryable_error_raises_immediately(self):
        """A non-retryable error is surfaced at once, with no retries/sleeps."""
        slept = []

        def bad_request():
            raise ValueError("malformed")

        with pytest.raises(ValueError):
            call_with_retries(bad_request, retryable=(RateLimitError,), sleep=slept.append)
        assert slept == []              # never waited — it's not transient


class TestBashFailures:
    def test_timeout_kills_container_and_reports(self, monkeypatch):
        """A hung command hits the outer timeout, the container is force-killed,
        and the registry is left clean (no leaked name)."""
        killed = []
        monkeypatch.setattr(tools, "_kill_container", lambda name: killed.append(name))

        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

        monkeypatch.setattr(tools.subprocess, "run", fake_run)

        out = tools.run_bash("sleep 999")
        assert "timed out" in out
        assert len(killed) == 1                     # the wedged container was killed
        assert tools._running_containers == set()   # nothing leaked

    def test_docker_missing_is_reported(self, monkeypatch):
        """If Docker isn't installed the tool returns a clear error, not a crash."""
        def fake_run(cmd, **kwargs):
            raise FileNotFoundError("docker")

        monkeypatch.setattr(tools.subprocess, "run", fake_run)
        out = tools.run_bash("echo hi")
        assert "Docker is not installed" in out
        assert tools._running_containers == set()   # finally-block still cleaned up


class TestCleanupHooks:
    def test_cleanup_kills_all_tracked_containers(self, monkeypatch):
        """The atexit/SIGTERM hook force-kills every still-running container."""
        killed = []
        monkeypatch.setattr(tools, "_kill_container", lambda name: killed.append(name))
        tools._running_containers.update({"agentcli-aaa", "agentcli-bbb"})

        tools._cleanup_containers()

        assert sorted(killed) == ["agentcli-aaa", "agentcli-bbb"]
        assert tools._running_containers == set()
