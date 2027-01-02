"""Tests for add-on initialization (_init_addon), packaging (build_addon), CI hygiene, and static invariants."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from tests._helpers import ADDON_DIR, ROOT


def _can_create_symlink(tmp_dir: Path) -> bool:
    probe_target = tmp_dir / "_sym_probe_target"
    probe_link = tmp_dir / "_sym_probe_link"
    try:
        probe_target.write_text("ok", encoding="utf-8")
        probe_link.symlink_to(probe_target)
        return True
    except OSError:
        return False
    finally:
        for p in (probe_link, probe_target):
            try:
                p.unlink()
            except OSError:
                pass


class TestAddonInitialization(unittest.TestCase):
    """Direct behavioral coverage for clinsym_for_anki._init_addon()."""

    def test_init_addon_outside_anki_returns_cleanly(self):
        import clinsym_for_anki

        with patch.dict(sys.modules, {"aqt": None}):
            # Should silently return when `aqt` cannot be imported (e.g. unit tests / CLI)
            self.assertIsNone(clinsym_for_anki._init_addon())

    def test_init_addon_inside_anki_wires_dirs_hooks_and_config_action(self):
        import clinsym_for_anki

        fake_aqt = types.ModuleType("aqt")
        fake_mw = MagicMock()
        fake_mw.addonManager = MagicMock()
        fake_aqt.mw = fake_mw

        ensure_dirs_mock = MagicMock()
        register_hooks_mock = MagicMock()
        open_settings_mock = MagicMock()

        fake_storage_mod = types.ModuleType("clinsym_for_anki.core.storage")
        fake_storage_mod.ensure_user_dirs = ensure_dirs_mock
        fake_browser_mod = types.ModuleType("clinsym_for_anki.ui.browser_integration")
        fake_browser_mod.register_hooks = register_hooks_mock
        fake_settings_mod = types.ModuleType("clinsym_for_anki.ui.settings_dialog")
        fake_settings_mod.open_settings_dialog = open_settings_mock

        with patch.dict(
            sys.modules,
            {
                "aqt": fake_aqt,
                "clinsym_for_anki.core.storage": fake_storage_mod,
                "clinsym_for_anki.ui.browser_integration": fake_browser_mod,
                "clinsym_for_anki.ui.settings_dialog": fake_settings_mod,
            },
        ):
            clinsym_for_anki._init_addon()

        ensure_dirs_mock.assert_called_once_with()
        register_hooks_mock.assert_called_once_with()
        fake_mw.addonManager.setConfigAction.assert_called_once()
        addon_name_arg, config_cb = fake_mw.addonManager.setConfigAction.call_args[0]
        self.assertEqual(addon_name_arg, clinsym_for_anki.__name__)
        # Invoking the registered Config callback must open Settings parented to mw
        config_cb()
        open_settings_mock.assert_called_once_with(parent=fake_mw)

    def test_init_addon_handles_missing_mw_or_failing_set_config_action(self):
        import clinsym_for_anki

        for mw_obj in (
            None,
            types.SimpleNamespace(addonManager=None),
            types.SimpleNamespace(
                addonManager=types.SimpleNamespace(
                    setConfigAction=MagicMock(side_effect=RuntimeError("boom"))
                )
            ),
        ):
            fake_aqt = types.ModuleType("aqt")
            fake_aqt.mw = mw_obj

            ensure_dirs_mock = MagicMock()
            register_hooks_mock = MagicMock()
            fake_storage_mod = types.ModuleType("clinsym_for_anki.core.storage")
            fake_storage_mod.ensure_user_dirs = ensure_dirs_mock
            fake_browser_mod = types.ModuleType("clinsym_for_anki.ui.browser_integration")
            fake_browser_mod.register_hooks = register_hooks_mock
            fake_settings_mod = types.ModuleType("clinsym_for_anki.ui.settings_dialog")
            fake_settings_mod.open_settings_dialog = MagicMock()

            with patch.dict(
                sys.modules,
                {
                    "aqt": fake_aqt,
                    "clinsym_for_anki.core.storage": fake_storage_mod,
                    "clinsym_for_anki.ui.browser_integration": fake_browser_mod,
                    "clinsym_for_anki.ui.settings_dialog": fake_settings_mod,
                },
            ):
                clinsym_for_anki._init_addon()

            ensure_dirs_mock.assert_called_once_with()
            register_hooks_mock.assert_called_once_with()


class TestBuildAddonPackaging(unittest.TestCase):
    """Packaging, secret scanning, symlink guards, and reproducible ZIP verification."""

    @staticmethod
    def _load_build_module():
        spec = importlib.util.spec_from_file_location("build_addon_test_mod", str(ROOT / "scripts" / "build_addon.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_build_package_excludes_junk_and_blocks_leaked_secrets(self):
        build_mod = self._load_build_module()

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            addon = tp / "clinsym_for_anki"
            (addon / "core").mkdir(parents=True)
            (addon / "__pycache__").mkdir()
            (addon / "user_files").mkdir()
            (addon / "__init__.py").write_text("# init\n", encoding="utf-8")
            (addon / "manifest.json").write_text('{"package":"clinsym_for_anki"}', encoding="utf-8")
            (addon / "config.json").write_text('{"gemini_api_key": ""}', encoding="utf-8")
            (addon / "core" / "mod.py").write_text("X = 1\n", encoding="utf-8")
            (addon / "__pycache__" / "mod.cpython-311.pyc").write_bytes(b"pyc")
            (addon / ".DS_Store").write_bytes(b"ds")
            (addon / "meta.json").write_text("{}", encoding="utf-8")
            (addon / "user_files" / "settings.json").write_text('{"gemini_api_key":"secret"}', encoding="utf-8")
            out_zip = tp / "out.ankiaddon"

            with patch.multiple(build_mod, ROOT=tp, ADDON_DIR=addon, OUTPUT_FILE=out_zip):
                built = build_mod.build_package()
                self.assertEqual(built, out_zip)
                with zipfile.ZipFile(out_zip) as zf:
                    names = set(zf.namelist())
                self.assertEqual(names, {"__init__.py", "manifest.json", "config.json", "core/mod.py"})

                # Non-empty gemini_api_key in config.json refused
                (addon / "config.json").write_text('{"gemini_api_key": "real_key"}', encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    build_mod.build_package()
                (addon / "config.json").write_text('{"gemini_api_key": ""}', encoding="utf-8")

                # Leaked AIza key in source refused + temp file cleaned up
                (addon / "core" / "leak.py").write_text('K = "AIzaSyLeakedTestKey1234567890123"\n', encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    build_mod.build_package()
                (addon / "core" / "leak.py").unlink()
                self.assertEqual(list(tp.glob(".clinsym_build_*")), [])

                # Symlink inside included dir refused (when OS allows creating symlinks)
                if _can_create_symlink(tp):
                    link_p = addon / "core" / "bad_link.py"
                    link_p.symlink_to(addon / "__init__.py")
                    with self.assertRaises(RuntimeError):
                        build_mod.build_package()
                    link_p.unlink()

    def test_build_scanner_catches_multi_provider_secrets_in_all_text_files(self):
        build_mod = self._load_build_module()

        secret_cases = [
            ("settings.conf", "api_key=AIzaSyTestConfKey1234567890abcd\n"),
            ("NOTES", "key is AIzaSyTestExtless1234567890abcd\n"),
            ("core/prefixed.py", 'X = "_AIzaSyPrefixedKey1234567890abcd"\n'),
            ("core/dash.py", 'X = "AIzaSyTrailingDash1234567890-"\n'),
            ("core/cert.txt", "-----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBg==\n"),
            ("core/gh.py", 'T = "ghp_1234567890abcdefghij1234567890abcd"\n'),
            ("core/aws.py", 'A = "AKIAIOSFODNN7EXAMPLE"\n'),
            ("core/openai.py", 'O = "sk-proj-1234567890abcdefghij1234567890"\n'),
            ("core/jwt.txt", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF1234567890\n"),
        ]

        for rel_name, content in secret_cases:
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td)
                addon = tp / "clinsym_for_anki"
                (addon / "core").mkdir(parents=True)
                (addon / "__init__.py").write_text("# clean\n", encoding="utf-8")
                (addon / "config.json").write_text('{"gemini_api_key": ""}', encoding="utf-8")
                target = addon / rel_name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                out_zip = tp / "out.ankiaddon"
                with patch.multiple(build_mod, ROOT=tp, ADDON_DIR=addon, OUTPUT_FILE=out_zip):
                    with self.assertRaises(RuntimeError, msg=f"Scanner missed secret in {rel_name}"):
                        build_mod.build_package()

    def test_build_reproducible_zip_uses_output_dir_and_ignores_excluded_symlinks(self):
        build_mod = self._load_build_module()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            addon = tmp_path / "clinsym_for_anki"
            (addon / "core").mkdir(parents=True)
            (addon / "user_files").mkdir(parents=True)
            (addon / "__init__.py").write_text("# init\n", encoding="utf-8")
            (addon / "manifest.json").write_text('{"name":"ClinSym"}\n', encoding="utf-8")
            (addon / "config.json").write_text('{"gemini_api_key": ""}\n', encoding="utf-8")
            (addon / "core" / "mod.py").write_text("X = 1\n", encoding="utf-8")

            can_sym = _can_create_symlink(tmp_path)
            ext_target = tmp_path / "outside.txt"
            ext_target.write_text("ignored", encoding="utf-8")
            if can_sym:
                (addon / "user_files" / "cache_link").symlink_to(ext_target)

            out_dir = tmp_path / "dist_subdir"
            out_file = out_dir / "out.ankiaddon"

            mkstemp_dirs: list[str] = []
            orig_mkstemp = tempfile.mkstemp

            def _spy_mkstemp(*args, **kwargs):
                mkstemp_dirs.append(str(kwargs.get("dir", "")))
                return orig_mkstemp(*args, **kwargs)

            with patch.object(build_mod, "ROOT", tmp_path), patch.object(
                build_mod, "ADDON_DIR", addon
            ), patch.object(build_mod, "OUTPUT_FILE", out_file), patch.object(
                build_mod.tempfile, "mkstemp", side_effect=_spy_mkstemp
            ):
                built1 = build_mod.build_package()
                self.assertEqual(Path(mkstemp_dirs[-1]).resolve(), out_dir.resolve())
                h1 = hashlib.sha256(built1.read_bytes()).hexdigest()

                with zipfile.ZipFile(built1, "r") as zf:
                    self.assertIsNone(zf.testzip())
                    for zi in zf.infolist():
                        self.assertEqual(zi.date_time, (2025, 1, 1, 0, 0, 0))

                for p in addon.rglob("*.py"):
                    os.utime(p, (1700000000, 1700000000))
                built2 = build_mod.build_package()
                h2 = hashlib.sha256(built2.read_bytes()).hexdigest()
                self.assertEqual(h1, h2)

                if can_sym:
                    (addon / "core" / "bad_link.py").symlink_to(ext_target)
                    with self.assertRaises(RuntimeError):
                        build_mod.build_package()


class TestRepositoryInvariantsAndCI(unittest.TestCase):
    """Static invariants: Python 3.9 compatibility, AGPLv3 license, config, .gitignore, CI hygiene."""

    def test_no_python39_incompatible_stdlib_methods_ast(self):
        """AST check: no `.removeprefix()`, `.removesuffix()`, or `.is_relative_to()` calls in addon/scripts."""
        py39_only_attrs = {"removeprefix", "removesuffix", "is_relative_to"}
        violations: list[str] = []
        for scan_dir in (ADDON_DIR, ROOT / "scripts"):
            for p in sorted(scan_dir.rglob("*.py")):
                tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and node.attr in py39_only_attrs:
                        violations.append(f"{p.relative_to(ROOT)}:{node.lineno} uses .{node.attr}")
        self.assertEqual(violations, [], f"Python 3.9-incompatible attribute usages found: {violations}")

    def test_no_global_anki_or_onigiri_monkey_patches_ast(self):
        forbidden_attrs = {
            "top_toolbar_did_init_links",
            "deck_browser_will_render_content",
            "_showBottom",
        }
        for py_file in sorted(ADDON_DIR.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, forbidden_attrs, f"Forbidden attr {node.attr} in {py_file}")
                    if (
                        node.attr == "setStyleSheet"
                        and isinstance(node.value, ast.Name)
                        and node.value.id in ("QApplication", "app")
                    ):
                        self.fail(f"Forbidden global QApplication.setStyleSheet in {py_file}")

    def test_removed_legacy_features_absent_from_addon(self):
        all_addon_files = list(ADDON_DIR.rglob("*.py")) + [
            ADDON_DIR / "config.json",
            ADDON_DIR / "config.md",
            ADDON_DIR / "assets" / "logo_universal.svg",
        ]
        forbidden_tokens = [
            "ClinSym SSM",
            "Esame SSM",
            "Punteggio SSM",
            "labModal",
            "timerText",
            "toggleFlag",
            "hammers_difficulty",
            "🔨",
            "created_cards_deck",
            "missed_card_tag",
            "tag_missed_cards",
            "ssm_scoring_enabled",
            "build_remediation_flashcard",
            "LAB_REFERENCE_VALUES",
            "ollama_url",
            "ollama_enabled",
            "show_patient_svg",
            "Illustrazione clinica del paziente",
            "msd_source",
            "guidelines_source",
            "Onigiri",
            "onigiri",
            "(incluse doppie proiezioni)",
            "chk_excl_susp_def",
            "brand-sub",
            "btn_hide",
        ]
        for fp in all_addon_files:
            content = fp.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, content, f"Forbidden token {tok!r} found in {fp.name}")

    def test_manifest_config_and_legal_files(self):
        from clinsym_for_anki.core.open_access_media import USER_AGENT

        manifest = json.loads((ADDON_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "ClinSym for Anki")
        self.assertEqual(manifest["homepage"], "https://github.com/filcristallo/clinsymforanki")
        self.assertIn("https://github.com/filcristallo/clinsymforanki", USER_AGENT)

        cfg = json.loads((ADDON_DIR / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["ui_language"], "auto")
        self.assertEqual(cfg["question_language"], "auto")
        self.assertEqual(cfg["guideline_profile"], "auto")
        self.assertTrue(cfg["exclude_suspended"])
        self.assertTrue(cfg["gemini_web_search_enabled"])
        self.assertNotIn("ollama_enabled", cfg)
        self.assertNotIn("show_patient_svg", cfg)

        # Full GNU AGPLv3 LICENSE in both repo root and bundled add-on
        root_lic = ROOT / "LICENSE"
        addon_lic = ADDON_DIR / "LICENSE"
        self.assertTrue(root_lic.is_file())
        self.assertTrue(addon_lic.is_file())
        root_txt = root_lic.read_text(encoding="utf-8")
        addon_txt = addon_lic.read_text(encoding="utf-8")
        self.assertEqual(root_txt, addon_txt)
        self.assertGreaterEqual(len(root_txt), 34000)
        for marker in (
            "GNU AFFERO GENERAL PUBLIC LICENSE",
            "Version 3, 19 November 2007",
            "TERMS AND CONDITIONS",
            "13. Remote Network Interaction; Use with the GNU General Public License.",
            "END OF TERMS AND CONDITIONS",
            "AGPL-3.0-or-later",
            "https://github.com/filcristallo/clinsymforanki",
            "MEDICAL / EDUCATIONAL DISCLAIMER",
        ):
            self.assertIn(marker, root_txt)

        # README legal, privacy, and AnkiWeb compliance
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        readme_low = readme.lower()
        self.assertNotIn("AMBOSS", readme)
        self.assertNotIn("Onigiri", readme)
        self.assertIn("https://github.com/filcristallo/clinsymforanki", readme)
        self.assertIn("https://buymeacoffee.com/filippocristallo", readme)
        self.assertIn("AGPL-3.0", readme)
        self.assertIn("gemini-embedding-001", readme_low)
        self.assertIn("full extracted text", readme_low)
        self.assertIn("free", readme_low)
        self.assertIn("paid", readme_low)
        self.assertIn("phi/pii", readme_low)

        # config.md documentation completeness
        cfg_md = (ADDON_DIR / "config.md").read_text(encoding="utf-8")
        for token in (
            "Configuration",
            "Main parameters",
            "Tools → Add-ons → Config",
            "ClinSym Settings",
            "Language & Interface",
            "single_key_shortcuts",
            "`A`–`E`",
            "`K`",
            "`V`",
        ):
            self.assertIn(token, cfg_md)

    def test_gitignore_rules_and_clean_tracked_files(self):
        gitignore = ROOT / ".gitignore"
        self.assertTrue(gitignore.is_file())

        must_ignore = [
            "__pycache__/x.pyc",
            "clinsym_for_anki/core/__pycache__/i18n.cpython-311.pyc",
            ".DS_Store",
            "clinsym_for_anki/.DS_Store",
            "ClinSym_for_Anki.ankiaddon",
            "clinsym_for_anki/user_files/settings.json",
            "clinsym_for_anki/user_files/session_history.json",
            "meta.json",
            ".env",
            "secret.key",
            "cert.pem",
        ]
        for rel_p in must_ignore:
            proc = subprocess.run(
                ["git", "check-ignore", "--no-index", "-q", rel_p],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
            )
            self.assertEqual(proc.returncode, 0, f".gitignore must ignore {rel_p!r}")

        for rel_p in ("clinsym_for_anki/user_files/.gitkeep", "clinsym_for_anki/config.json", "README.md"):
            proc = subprocess.run(
                ["git", "check-ignore", "--no-index", "-q", rel_p],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
            )
            self.assertNotEqual(proc.returncode, 0, f".gitignore must NOT ignore {rel_p!r}")

        # Tracked files must never contain generated/binary/runtime artifacts
        ls_proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=True,
        )
        tracked = [line.strip() for line in ls_proc.stdout.splitlines() if line.strip()]
        bad_tracked = [
            f
            for f in tracked
            if f.endswith(".pyc")
            or f.endswith(".DS_Store")
            or f.endswith(".ankiaddon")
            or f == "clinsym_for_anki/user_files/session_history.json"
        ]
        self.assertEqual(bad_tracked, [])

    def test_ci_hygiene_script_execution_and_rejection_cases(self):
        # Execute the exact Verify repository hygiene snippet from .github/workflows/ci.yml
        ci_path = ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file())
        ci_txt = ci_path.read_text(encoding="utf-8")
        self.assertIn("unittest", ci_txt)
        self.assertIn("scripts/build_addon.py", ci_txt)
        self.assertIn(".pyc", ci_txt)
        self.assertIn(".DS_Store", ci_txt)

        m_hygiene = re.search(
            r"name:\s*Verify repository hygiene\s+run:\s*\|\s+python\s+-B\s+-c\s+\"(.*?)\"",
            ci_txt,
            re.DOTALL,
        )
        self.assertIsNotNone(m_hygiene, "Could not extract Verify repository hygiene script from ci.yml")
        hygiene_script = textwrap.dedent(m_hygiene.group(1)).strip()

        real_proc = subprocess.run(
            [sys.executable, "-B", "-c", hygiene_script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
        )
        self.assertEqual(real_proc.returncode, 0, f"CI hygiene failed:\n{real_proc.stdout}\n{real_proc.stderr}")
        self.assertIn("Repository hygiene OK", real_proc.stdout)

        def _run_hygiene_with_mocked_tracked(files_list: list[str]) -> subprocess.CompletedProcess:
            wrapper = (
                "import subprocess\n"
                f"_FAKE = {files_list!r}\n"
                "subprocess.check_output = lambda *a, **kw: '\\n'.join(_FAKE) + '\\n'\n"
                f"exec({hygiene_script!r}, {{}})\n"
            )
            return subprocess.run(
                [sys.executable, "-B", "-c", wrapper],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10.0,
            )

        allowed_proc = _run_hygiene_with_mocked_tracked(
            [".vscode/settings.json", "clinsym_for_anki/user_files/.gitkeep", "README.md"]
        )
        self.assertEqual(allowed_proc.returncode, 0, allowed_proc.stderr)

        for forbidden_path in (
            "clinsym_for_anki/user_files/settings.json",
            "clinsym_for_anki/settings.json",
            "settings.json",
            "clinsym_for_anki/user_files/session_history.json",
            "clinsym_for_anki/user_files/rag_cache/rag_fts5.sqlite3",
            "clinsym_for_anki/meta.json",
        ):
            bad_proc = _run_hygiene_with_mocked_tracked([".vscode/settings.json", forbidden_path])
            self.assertNotEqual(bad_proc.returncode, 0, f"CI hygiene failed to reject {forbidden_path!r}")

    def test_vscode_settings_and_no_silent_node_passthrough_in_tests(self):
        vscode_path = ROOT / ".vscode" / "settings.json"
        if vscode_path.is_file():
            vscode_cfg = json.loads(vscode_path.read_text(encoding="utf-8"))
            args = list(vscode_cfg.get("python.testing.unittestArgs") or [])
            self.assertIn("./tests", args)
            self.assertNotIn("./clinsym_for_anki", args)

        # Across all test files, never silently gate Node tests with `if shutil.which("node"):` — use @requires_node / @unittest.skipUnless
        for tf in sorted((ROOT / "tests").glob("test_*.py")):
            tree = ast.parse(tf.read_text(encoding="utf-8"), filename=str(tf))
            for node in ast.walk(tree):
                if isinstance(node, ast.If) and isinstance(node.test, ast.Call):
                    fn = node.test.func
                    if (
                        isinstance(fn, ast.Attribute)
                        and fn.attr == "which"
                        and node.test.args
                        and isinstance(node.test.args[0], ast.Constant)
                        and node.test.args[0].value == "node"
                    ):
                        self.fail(
                            f"{tf.name}:{node.lineno} silently gates Node.js with `if ...which('node'):` "
                            "instead of @requires_node / @unittest.skipUnless"
                        )


if __name__ == "__main__":
    unittest.main()
