"""Exponential-backoff retry for transient model-API failures.

Rate limits, timeouts, dropped connections and 5xx errors are temporary — the
right response is to wait and try again, not to crash the turn. Permanent
errors (bad request, auth) are NOT in the retryable set, so they surface
immediately instead of being retried pointlessly.

`call_with_retries` takes a zero-arg callable so it works for both the
streaming and non-streaming create() calls, and injects `sleep` so tests can
run instantly without real delays.
"""

import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

# Errors worth retrying: the request never reached the model, or the model was
# momentarily overloaded. Everything else (auth, malformed request) is a bug to
# surface, not retry.
RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)

MAX_ATTEMPTS = 5
BASE_DELAY = 1.0  # seconds; doubles each attempt: 1, 2, 4, 8


def call_with_retries(
    make_call,
    *,
    retryable=RETRYABLE,
    max_attempts=MAX_ATTEMPTS,
    base_delay=BASE_DELAY,
    sleep=time.sleep,
    console=None,
):
    """Run make_call(), retrying transient failures with exponential backoff.

    Returns make_call()'s result. Re-raises the last error once the retry
    budget is exhausted, or immediately for any non-retryable error."""
    attempt = 0
    while True:
        try:
            return make_call()
        except retryable as e:  # noqa: B012 — intentional retry on transient errors
            attempt += 1
            if attempt >= max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            if console is not None:
                console.print(
                    f"[yellow]  API {type(e).__name__}; retrying "
                    f"{attempt}/{max_attempts - 1} in {delay:.1f}s…[/yellow]"
                )
            sleep(delay)
