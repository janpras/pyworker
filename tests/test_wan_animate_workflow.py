"""GPU-independent tests for WAN Animate workflow preparation."""

import json
import tempfile
import unittest
from pathlib import Path

from workers.wan_animate.workflow import (
    PRODUCTION_WORKFLOW,
    BENCHMARK_WORKFLOW,
    BENCHMARK_IMAGE,
    BENCHMARK_VIDEO,
    build_request_payload,
    build_benchmark_payload,
    prepare_benchmark_assets,
    safe_request_id,
    validate_https_url,
)


class WanAnimateWorkflowTests(unittest.TestCase):

    def setUp(self):
        self.image_url = (
            "https://example.r2.cloudflarestorage.com/"
            "bucket/reference.png?X-Amz-Signature=test"
        )
        self.video_url = (
            "https://example.r2.cloudflarestorage.com/"
            "bucket/driving.mp4?X-Amz-Signature=test"
        )

    def test_production_workflow_exists(self):
        self.assertTrue(PRODUCTION_WORKFLOW.is_file())

    def test_benchmark_workflow_exists(self):
        self.assertTrue(BENCHMARK_WORKFLOW.is_file())

    def test_benchmark_assets_exist(self):
        self.assertTrue(BENCHMARK_IMAGE.is_file())
        self.assertTrue(BENCHMARK_VIDEO.is_file())

    def test_request_patches_production_workflow(self):
        result = build_request_payload({
            "input": {
                "request_id": "test-request-001",
                "reference_image_url": self.image_url,
                "driving_video_url": self.video_url,
                "positive_prompt": "A woman dancing naturally",
                "negative_prompt": "blurry, distorted",
            }
        })

        body = result["input"]
        workflow = body["workflow_json"]

        self.assertEqual(body["request_id"], "test-request-001")
        self.assertEqual(
            workflow["10"]["inputs"]["image"],
            self.image_url,
        )
        self.assertEqual(
            workflow["145"]["inputs"]["file"],
            self.video_url,
        )
        self.assertEqual(
            workflow["21"]["inputs"]["text"],
            "A woman dancing naturally",
        )
        self.assertEqual(
            workflow["1"]["inputs"]["text"],
            "blurry, distorted",
        )
        self.assertEqual(
            workflow["243"]["inputs"]["filename_prefix"],
            "video/test-request-001/wan_animate",
        )

    def test_request_accepts_flat_input(self):
        result = build_request_payload({
            "reference_image_url": self.image_url,
            "driving_video_url": self.video_url,
        })

        self.assertIn("workflow_json", result["input"])

    def test_http_url_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_https_url("http://example.com/file.mp4", "video")

    def test_missing_url_is_rejected(self):
        with self.assertRaises(ValueError):
            build_request_payload({
                "reference_image_url": self.image_url,
            })

    def test_unsafe_request_id_is_sanitized(self):
        result = safe_request_id("../../my request")
        self.assertNotIn("/", result)
        self.assertNotIn(" ", result)

    def test_benchmark_assets_are_copied(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir)

            prepare_benchmark_assets(target)

            copied_image = target / BENCHMARK_IMAGE.name
            copied_video = target / BENCHMARK_VIDEO.name

            self.assertTrue(copied_image.is_file())
            self.assertTrue(copied_video.is_file())
            self.assertEqual(
                copied_image.stat().st_size,
                BENCHMARK_IMAGE.stat().st_size,
            )
            self.assertEqual(
                copied_video.stat().st_size,
                BENCHMARK_VIDEO.stat().st_size,
            )

    def test_benchmark_payload_uses_benchmark_workflow(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = build_benchmark_payload(temp_dir)
            workflow = result["input"]["workflow_json"]

            self.assertEqual(
                workflow["10"]["inputs"]["image"],
                BENCHMARK_IMAGE.name,
            )
            self.assertEqual(
                workflow["145"]["inputs"]["file"],
                BENCHMARK_VIDEO.name,
            )
            self.assertTrue(
                result["input"]["request_id"].startswith("wan-benchmark-")
            )


if __name__ == "__main__":
    unittest.main()
