"""WAN 2.2 Animate workflow preparation for Vast Serverless."""

import json
import re
import shutil
import uuid
from pathlib import Path
from urllib.parse import urlsplit

WORKER_DIR = Path(__file__).resolve().parent
WORKFLOW_DIR = WORKER_DIR / "workflows"
ASSET_DIR = WORKER_DIR / "benchmark_assets"

PRODUCTION_WORKFLOW = WORKFLOW_DIR / "wan2_2_animate_move.json"
BENCHMARK_WORKFLOW = WORKFLOW_DIR / "wan2_2_animate_benchmark.json"

BENCHMARK_IMAGE = ASSET_DIR / "wan_animate_benchmark_reference.png"
BENCHMARK_VIDEO = ASSET_DIR / "wan_animate_benchmark_driving.mp4"

REFERENCE_NODE = "10"
DRIVING_VIDEO_NODE = "145"
POSITIVE_PROMPT_NODE = "21"
NEGATIVE_PROMPT_NODE = "1"
OUTPUT_NODE = "243"

DEFAULT_POSITIVE_PROMPT = (
    "Photorealistic character performing the driving motion; "
    "preserve the reference character identity."
)


def load_workflow(path=PRODUCTION_WORKFLOW):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"WAN workflow not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        workflow = json.load(file)

    if not isinstance(workflow, dict):
        raise ValueError(f"Workflow must be a JSON object: {path}")

    return workflow


def validate_https_url(value, field_name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required")

    value = value.strip()

    if len(value) > 8192:
        raise ValueError(f"{field_name} is too long")

    parsed = urlsplit(value)

    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"{field_name} must be a valid HTTPS URL")

    if parsed.username or parsed.password:
        raise ValueError(f"{field_name} must not contain URL credentials")

    return value


def safe_request_id(value=None):
    if value is None or str(value).strip() == "":
        return uuid.uuid4().hex

    value = re.sub(r"[^A-Za-z0-9_-]", "-", str(value).strip())
    value = value.strip("-_")

    if not value:
        return uuid.uuid4().hex

    return value[:80]


def _node(workflow, node_id, input_name):
    node = workflow.get(node_id)

    if not isinstance(node, dict):
        raise ValueError(f"Required workflow node is missing: {node_id}")

    inputs = node.get("inputs")

    if not isinstance(inputs, dict) or input_name not in inputs:
        raise ValueError(
            f"Workflow node {node_id} is missing input {input_name}"
        )

    return inputs


def build_request_payload(payload, workflow_path=PRODUCTION_WORKFLOW):
    """
    Convert a Vast request payload into the ai-dock wrapper request body.

    Accepts either:
        {"input": {...}}
    or:
        {...}
    """

    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object")

    data = payload.get("input", payload)

    if not isinstance(data, dict):
        raise ValueError("Request input must be a JSON object")

    image_url = validate_https_url(
        data.get("reference_image_url"),
        "reference_image_url",
    )

    video_url = validate_https_url(
        data.get("driving_video_url"),
        "driving_video_url",
    )

    request_id = safe_request_id(data.get("request_id"))

    positive_prompt = data.get(
        "positive_prompt",
        DEFAULT_POSITIVE_PROMPT,
    )

    if not isinstance(positive_prompt, str) or not positive_prompt.strip():
        raise ValueError("positive_prompt must be a non-empty string")

    if len(positive_prompt) > 10000:
        raise ValueError("positive_prompt exceeds 10000 characters")

    workflow = load_workflow(workflow_path)

    _node(workflow, REFERENCE_NODE, "image")["image"] = image_url
    _node(workflow, DRIVING_VIDEO_NODE, "file")["file"] = video_url
    _node(workflow, POSITIVE_PROMPT_NODE, "text")["text"] = positive_prompt

    negative_prompt = data.get("negative_prompt")

    if negative_prompt is not None:
        if not isinstance(negative_prompt, str):
            raise ValueError("negative_prompt must be a string")

        if len(negative_prompt) > 10000:
            raise ValueError("negative_prompt exceeds 10000 characters")

        _node(workflow, NEGATIVE_PROMPT_NODE, "text")["text"] = negative_prompt

    output_prefix = f"video/{request_id}/wan_animate"
    _node(workflow, OUTPUT_NODE, "filename_prefix")[
        "filename_prefix"
    ] = output_prefix

    return {
        "input": {
            "request_id": request_id,
            "workflow_json": workflow,
        }
    }


def prepare_benchmark_assets(input_dir=None):
    """Copy the benchmark fixtures into ComfyUI's input directory."""

    if input_dir is None:
        input_dir = Path(
            __import__("os").environ.get(
                "COMFYUI_INPUT_DIR",
                "/workspace/ComfyUI/input",
            )
        )

    input_dir = Path(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    assets = [
        (BENCHMARK_IMAGE, input_dir / BENCHMARK_IMAGE.name),
        (BENCHMARK_VIDEO, input_dir / BENCHMARK_VIDEO.name),
    ]

    for source, destination in assets:
        if not source.is_file():
            raise FileNotFoundError(
                f"Required WAN benchmark asset is missing: {source}"
            )

        shutil.copy2(source, destination)

        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError(
                f"Benchmark asset copy failed: {destination}"
            )

    return input_dir


def build_benchmark_payload(input_dir=None):
    """Build the real, shortened WAN Animate startup benchmark."""

    prepare_benchmark_assets(input_dir)

    workflow = load_workflow(BENCHMARK_WORKFLOW)

    return {
        "input": {
            "request_id": f"wan-benchmark-{uuid.uuid4().hex[:12]}",
            "workflow_json": workflow,
        }
    }

