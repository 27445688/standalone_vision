"""Run regression tests without the explicit real-model forward test."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODEL_TESTS = {"unified_runtime.test_face_expression.FaceExpressionRuntimeTests.test_official_model_has_expected_shape_and_probabilities"}


def flatten(suite):
    for case in suite:
        if isinstance(case, unittest.TestSuite):
            yield from flatten(case)
        else:
            yield case


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="Also initialize and run the real ONNX expression model")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    discovered = list(flatten(unittest.defaultTestLoader.discover(str(ROOT), pattern="test_*.py", top_level_dir=str(ROOT))))
    excluded = [case.id() for case in discovered if not args.models and case.id() in MODEL_TESTS]
    cases = [case for case in discovered if case.id() not in excluded]
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(cases))
    report = {"timestamp": datetime.now(timezone.utc).isoformat(), "tests_run": result.testsRun,
              "passed": result.wasSuccessful(), "failures": len(result.failures), "errors": len(result.errors),
              "excluded_model_tests": excluded, "duration_s": round(time.monotonic() - started, 3),
              "failure_details": [{"test": test.id(), "traceback": trace} for test, trace in result.failures + result.errors]}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
