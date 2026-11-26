"""Vast Serverless worker for WAN 2.2 Animate Move."""

import logging
import threading
import time
import urllib.request
from pathlib import Path

from vastai import (
    Worker,
    WorkerConfig,
    HandlerConfig,
    LogActionConfig,
    BenchmarkConfig,
)

from .workflow import (
    build_request_payload,
    build_benchmark_payload,
    prepare_benchmark_assets,
)

MODEL_SERVER_URL = "http://127.0.0.1"
MODEL_SERVER_PORT = 18288
MODEL_LOG_FILE = "/var/log/portal/api-wrapper.log"
MODEL_HEALTHCHECK_ENDPOINT = "/health"

MODEL_LOAD_LOG_MSG = ["BACKENDS_READY"]

MODEL_ERROR_LOG_MSGS = [
    "BACKENDS_READY_TIMEOUT",
    "BACKEND_UNRECOVERABLE",
    "Application startup failed",
]

MODEL_INFO_LOG_MSGS = []

_COMFY_BACKEND_URL = "http://127.0.0.1:18188/system_stats"
_WRAPPER_HEALTH_URL = (
    f"{MODEL_SERVER_URL}:{MODEL_SERVER_PORT}"
    f"{MODEL_HEALTHCHECK_ENDPOINT}"
)

_READINESS_DEADLINE_S = 600
_READINESS_PROBE_INTERVAL_S = 5
_READINESS_PROBE_GRACE_S = 10

log = logging.getLogger(__name__)


def _probe(url):
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "wan-animate-readiness-check"},
        )

        with urllib.request.urlopen(request, timeout=5) as response:
            return 200 <= response.status < 300

    except Exception:
        return False


def _readiness_shim():
    """Signal readiness after both ComfyUI and its API wrapper respond."""

    time.sleep(_READINESS_PROBE_GRACE_S)
    deadline = time.monotonic() + _READINESS_DEADLINE_S

    while time.monotonic() < deadline:
        if _probe(_COMFY_BACKEND_URL) and _probe(_WRAPPER_HEALTH_URL):
            try:
                with open(MODEL_LOG_FILE, "a", encoding="utf-8") as file:
                    file.write(
                        "BACKENDS_READY "
                        "(synthesised by WAN Animate readiness shim)\n"
                    )

                log.info("WAN readiness shim: both services are reachable")
            except OSError as exc:
                log.warning(
                    "Could not write readiness signal to %s: %s",
                    MODEL_LOG_FILE,
                    exc,
                )

            return

        time.sleep(_READINESS_PROBE_INTERVAL_S)

    log.error(
        "WAN readiness shim: services not reachable within %s seconds",
        _READINESS_DEADLINE_S,
    )


def make_benchmark_payload():
    """The SDK calls this generator for the startup benchmark."""

    return build_benchmark_payload()


def main():
    log.info("Preparing WAN Animate benchmark assets")

    # Fail early if benchmark fixtures cannot be copied.
    prepare_benchmark_assets()

    log.info("WAN Animate benchmark assets are ready")

    worker_config = WorkerConfig(
        model_server_url=MODEL_SERVER_URL,
        model_server_port=MODEL_SERVER_PORT,
        model_log_file=MODEL_LOG_FILE,
        model_healthcheck_url=MODEL_HEALTHCHECK_ENDPOINT,
        handlers=[
            HandlerConfig(
                route="/generate/sync",
                allow_parallel_requests=False,
                max_queue_time=10.0,
                request_parser=build_request_payload,
                benchmark_config=BenchmarkConfig(
                    generator=make_benchmark_payload,
                    runs=1,
                    concurrency=1,
                    do_warmup=False,
                ),
            )
        ],
        log_action_config=LogActionConfig(
            on_load=MODEL_LOAD_LOG_MSG,
            on_error=MODEL_ERROR_LOG_MSGS,
            on_info=MODEL_INFO_LOG_MSGS,
        ),
    )

    threading.Thread(
        target=_readiness_shim,
        name="wan-readiness-shim",
        daemon=True,
    ).start()

    Worker(worker_config).run()


if __name__ == "__main__":
    main()
