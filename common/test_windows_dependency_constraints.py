from __future__ import annotations

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value.strip().lower())


class WindowsDependencyConstraintTests(unittest.TestCase):
    def test_every_requirements_profile_loads_existing_shared_constraints(self) -> None:
        constraint_path = (ROOT / "constraints-windows.txt").resolve()
        self.assertTrue(constraint_path.is_file())
        profiles = (
            ROOT / "requirements-windows.txt",
            ROOT / "requirements-camera.txt",
            ROOT / "face_runtime" / "requirements.txt",
            ROOT / "face_runtime" / "requirements-opencv-sface.txt",
            ROOT / "object_runtime" / "requirements.txt",
        )
        for profile in profiles:
            with self.subTest(profile=profile.relative_to(ROOT)):
                lines = [
                    line.strip()
                    for line in profile.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ]
                references = [line[2:].strip() for line in lines if line.startswith("-c")]
                self.assertEqual(len(references), 1)
                self.assertEqual((profile.parent / references[0]).resolve(), constraint_path)
                self.assertTrue((profile.parent / references[0]).is_file())

    def test_all_named_runtime_requirements_have_exact_direct_pins(self) -> None:
        pins: dict[str, str] = {}
        for line in (ROOT / "constraints-windows.txt").read_text(
            encoding="utf-8"
        ).splitlines():
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            package, separator, version = text.partition("==")
            self.assertEqual(separator, "==", msg=f"constraint is not exact: {text}")
            self.assertTrue(version)
            pins[_name(package)] = version

        for relative in (
            "requirements-windows.txt",
            "requirements-camera.txt",
            "face_runtime/requirements.txt",
            "face_runtime/requirements-opencv-sface.txt",
            "object_runtime/requirements.txt",
        ):
            profile = ROOT / relative
            for line in profile.read_text(encoding="utf-8").splitlines():
                text = line.strip()
                if not text or text.startswith(("#", "-c")):
                    continue
                if " @ " in text:
                    package, url = text.split(" @ ", 1)
                    self.assertEqual(_name(package), "clip")
                    self.assertRegex(url, r"/[0-9a-f]{40}\.zip$")
                    continue
                package = re.split(r"[<>=!~\[]", text, maxsplit=1)[0]
                self.assertIn(
                    _name(package),
                    pins,
                    msg=f"{relative} dependency lacks an exact Windows pin: {text}",
                )

    def test_attention_only_installer_uses_the_same_constraint_file(self) -> None:
        setup = (ROOT / "scripts" / "setup_windows.bat").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            '-m pip install -c "constraints-windows.txt" "websockets>=12,<16"',
            setup,
        )

    def test_face_profiles_install_one_gpu_first_onnxruntime_distribution(self) -> None:
        for relative in ("requirements-windows.txt", "face_runtime/requirements.txt"):
            text = (ROOT / relative).read_text(encoding="utf-8").lower()
            self.assertIn("onnxruntime-gpu", text)
            self.assertNotRegex(text, r"(?m)^onnxruntime(?:[<>=!~]|$)")
        constraints = (ROOT / "constraints-windows.txt").read_text(
            encoding="utf-8"
        ).lower()
        self.assertIn("onnxruntime-gpu==1.20.2", constraints)
        setup = (ROOT / "scripts" / "setup_windows.bat").read_text(
            encoding="utf-8"
        ).lower()
        self.assertIn(
            "pip uninstall -y onnxruntime onnxruntime-gpu",
            setup,
        )
        self.assertIn("cudaexecutionprovider", setup)
        self.assertIn("requirements-opencv-sface.txt", setup)

    def test_windows_preflight_uses_the_unified_runtime_model_check(self) -> None:
        for relative in (
            "scripts/check_windows.bat",
            "scripts/start_vision_windows.bat",
        ):
            text = (ROOT / relative).read_text(encoding="utf-8").lower()
            with self.subTest(relative=relative):
                self.assertIn('if "%enable_unified%"=="1"', text)
                self.assertIn('"%root%\\unified_runtime\\main.py"', text)
                self.assertIn("--check-models", text)
                self.assertNotIn('start "face runtime"', text)
                self.assertNotIn('start "object runtime"', text)

        setup = (ROOT / "scripts" / "setup_windows.bat").read_text(
            encoding="utf-8"
        ).lower()
        self.assertIn(
            'read_shared_config.py" model_backend --config '
            '"%root%\\face_runtime\\config.json"',
            setup,
        )
        self.assertNotIn("face.model_backend", setup)

    def test_attention_launch_switch_uses_attention_runtime_config(self) -> None:
        for relative in (
            "scripts/check_windows.bat",
            "scripts/start_vision_windows.bat",
            "scripts/start_attention_windows.bat",
        ):
            text = (ROOT / relative).read_text(encoding="utf-8").lower()
            with self.subTest(relative=relative):
                self.assertIn(
                    'read_shared_config.py" enabled --config '
                    '"%root%\\attention_runtime\\config.json" --boolean',
                    text,
                )
                self.assertNotIn("execution.server_enabled", text)

        for relative in (
            "scripts/check_windows.bat",
            "scripts/start_vision_windows.bat",
            "scripts/start_attention_windows.bat",
        ):
            text = (ROOT / relative).read_text(encoding="utf-8").lower()
            with self.subTest(runtime_config=relative):
                self.assertIn(
                    '--config "%root%\\attention_runtime\\config.json"',
                    text,
                )

    def test_runtime_launchers_keep_headless_as_preview_override(self) -> None:
        unified = (ROOT / "scripts" / "start_unified_windows.bat").read_text(
            encoding="utf-8"
        ).lower()
        self.assertIn('--config "%root%\\unified_runtime\\config.json"', unified)
        self.assertIn(
            'if "%headless%"=="1" set "extra_args=%extra_args% --headless"',
            unified,
        )

    def test_production_launcher_starts_one_publisher_and_one_unified_runtime(self) -> None:
        launcher = (ROOT / "scripts" / "start_vision_windows.bat").read_text(
            encoding="utf-8"
        ).lower()
        self.assertEqual(launcher.count("publish_reb_vision_ws_windows.bat"), 1)
        self.assertEqual(launcher.count("start_unified_windows.bat"), 1)
        self.assertEqual(launcher.count("start_visual_llm_windows.bat"), 1)
        self.assertNotIn("publish_reb_face_ws_windows.bat", launcher)
        self.assertNotIn("publish_reb_object_ws_windows.bat", launcher)
        self.assertNotIn("start_face_windows.bat", launcher)
        self.assertNotIn("start_object_windows.bat", launcher)
        for removed in (
            "publish_reb_face_ws_windows.bat",
            "publish_reb_object_ws_windows.bat",
            "start_face_windows.bat",
            "start_object_windows.bat",
        ):
            self.assertFalse((ROOT / "scripts" / removed).exists())

    def test_json_config_reader_is_not_tied_to_avoidance_schema(self) -> None:
        reader = (ROOT / "scripts" / "read_shared_config.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("a JSON config file", reader)
        self.assertIn('parser.add_argument("path"', reader)
        self.assertIn('"--config"', reader)


if __name__ == "__main__":
    unittest.main()
