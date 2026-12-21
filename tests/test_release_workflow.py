"""static checks on .github/workflows/release.yml and bump tooling to catch release bugs precommit."""

import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/release.yml"
RELEASE_NOTES = ROOT / ".github/release-notes.md"
BUMP_SCRIPT = ROOT / "tools/bump.py"
SHA_USES = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
FULL_SHA = re.compile(r"^[^@]+@[0-9a-f]{40}$")
BAD_TAG_GLOB = re.compile(r"v\[0-9\]\+")
LOCAL_PATH = re.compile(r"/(?:home|Users)/")


class ReleaseWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")

    def test_exists_and_ascii(self):
        self.assertTrue(WORKFLOW.is_file())
        self.assertTrue(self.text.isascii(), "workflow must be ASCII only")

    def test_tag_glob_has_no_regex_plus(self):
        top = self.text.split("\njobs:", 1)[0]
        self.assertIsNone(
            BAD_TAG_GLOB.search(top),
            "github actions tag filters use glob syntax, not regex '+'",
        )
        self.assertIn("v[0-9]*.[0-9]*.[0-9]*", top)

    def test_actions_pinned_to_full_sha(self):
        uses = [m.group(1) for line in self.text.splitlines() if (m := SHA_USES.match(line))]
        self.assertTrue(uses, "expected at least one uses: step")
        for ref in uses:
            self.assertRegex(ref, FULL_SHA, f"action not pinned to 40-char sha: {ref}")

    def test_concurrency_and_least_privilege(self):
        self.assertIn("cancel-in-progress: false", self.text)
        # top-level permissions must be read-only (write belongs only on publish)
        top = self.text.split("\njobs:", 1)[0]
        self.assertIn("contents: read", top)
        self.assertNotIn("contents: write", top)

    def test_no_workflow_level_secrets_or_local_paths(self):
        top = self.text.split("\njobs:", 1)[0]
        self.assertNotIn("secrets.", top, "scope secrets to individual steps, not workflow env")
        self.assertIsNone(LOCAL_PATH.search(self.text), "workflow must not contain local paths")

    def test_uses_gh_release_and_checksums(self):
        self.assertNotIn("softprops/action-gh-release", self.text)
        self.assertIn("gh release create", self.text)
        self.assertIn("--verify-tag", self.text)
        self.assertIn("--generate-notes", self.text)
        self.assertIn("SHA256SUMS", self.text)

    def test_deterministic_mise_and_cargo_build(self):
        self.assertIn('MISE_AUTO_INSTALL: "0"', self.text)
        self.assertIn("install_args: rust", self.text)
        if "cargo build" in self.text:
            self.assertIn("--locked", self.text)
            self.assertIn("--remap-path-prefix", self.text)

    def test_manifest_version_matches_tag(self):
        check_job = self.text.split("\n  build:", 1)[0]
        self.assertIn(
            "GITHUB_REF_NAME#v", check_job, "check job must verify manifest version == tag"
        )
        self.assertIn("Cargo.toml", check_job, "check job must read Cargo.toml version")

    def test_uses_standard_cargo_pkg_version(self):
        self.assertFalse((ROOT / "build.rs").exists(), "do not override version via build.rs")
        main_rs = (ROOT / "src/main.rs").read_text(encoding="utf-8")
        self.assertNotIn("APP_VERSION", main_rs)

    def test_release_notes_template_and_publish_wiring(self):
        self.assertTrue(RELEASE_NOTES.is_file(), ".github/release-notes.md is required")
        notes = RELEASE_NOTES.read_text(encoding="utf-8")
        self.assertTrue(notes.isascii(), "release notes must be ASCII only")
        self.assertIsNone(LOCAL_PATH.search(notes), "release notes must not contain local paths")
        self.assertIn("## install", notes)
        self.assertIn("reap install github.com/khimaros/metermate", notes)
        self.assertIn("SHA256SUMS", notes)
        self.assertIn("## quick start", notes)
        publish_job = self.text.split("\n  publish:", 1)[1]
        self.assertIn("actions/checkout@", publish_job, "publish job must checkout release notes")
        self.assertIn(".github/release-notes.md", publish_job)
        self.assertIn('--notes "$(cat .github/release-notes.md)" --generate-notes', publish_job)

    def test_reap_compatible_linux_tarball_assets(self):
        self.assertIn("x86_64-unknown-linux-gnu", self.text)
        self.assertIn("aarch64-unknown-linux-gnu", self.text)
        self.assertIn('name="metermate-${GITHUB_REF_NAME}-${{ matrix.target }}"', self.text)
        self.assertIn('tar -C dist -czf "dist/${name}.tar.gz" "${name}"', self.text)

    def test_canonical_makefile_targets_and_pinned_mise(self):
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        for target in (
            "build",
            "lint",
            "test",
            "test-e2e",
            "precommit",
            "bump",
            "release",
            "clean",
            "clean-intermediates",
        ):
            self.assertRegex(
                makefile,
                rf"(?m)^{re.escape(target)}:",
                f"Makefile missing canonical target {target}:",
            )
        self.assertRegex(
            makefile, r"(?m)^release:.*\bbuild\b", "release target must depend on build"
        )
        self.assertIn("SHA256SUMS", makefile)
        mise = (ROOT / "mise.toml").read_text(encoding="utf-8")
        self.assertNotIn('"latest"', mise, "pin exact tool versions in mise.toml instead of latest")
        for tool in ("rust", "python", "uv", "node", "cmake"):
            self.assertRegex(mise, rf"(?m)^{tool}\s*=", f"mise.toml missing pinned tool {tool}")


class BumpScriptTest(unittest.TestCase):
    def _write_pkg(self, root: pathlib.Path, version: str) -> None:
        (root / "Cargo.toml").write_text(
            f'[package]\nname = "demo"\nversion = "{version}"\nedition = "2021"\n',
            encoding="utf-8",
        )
        (root / "src").mkdir()
        (root / "src/main.rs").write_text("fn main() {}\n", encoding="utf-8")
        (root / "Cargo.lock").write_text(
            f'version = 4\n\n[[package]]\nname = "demo"\nversion = "{version}"\n',
            encoding="utf-8",
        )

    def _run_bump(
        self,
        root: pathlib.Path,
        *extra: str,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(BUMP_SCRIPT), "--root", str(root), *extra],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )

    def test_default_minor_bump_updates_manifest_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_pkg(root, "0.9.6")
            out = self._run_bump(root)
            self.assertIn('version = "0.10.0"', (root / "Cargo.toml").read_text(encoding="utf-8"))
            self.assertIn('version = "0.10.0"', (root / "Cargo.lock").read_text(encoding="utf-8"))
            self.assertIn("git tag v0.10.0", out.stdout)

    def test_patch_major_and_explicit_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self._write_pkg(root, "0.1.0")
            self._run_bump(root, "--level", "patch")
            self.assertIn('version = "0.1.1"', (root / "Cargo.toml").read_text(encoding="utf-8"))
            self._run_bump(root, "--level", "major")
            self.assertIn('version = "1.0.0"', (root / "Cargo.toml").read_text(encoding="utf-8"))
            self._run_bump(root, "--version", "v2.3.4")
            self.assertIn('version = "2.3.4"', (root / "Cargo.toml").read_text(encoding="utf-8"))
            self.assertIn('version = "2.3.4"', (root / "Cargo.lock").read_text(encoding="utf-8"))

    def test_bump_works_with_empty_cargo_home_and_preserves_third_party_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "proj"
            empty_cargo_home = base / "empty-cargo-home"
            root.mkdir()
            empty_cargo_home.mkdir()
            (root / "Cargo.toml").write_text(
                '[package]\nname = "demo"\nversion = "0.9.6"\nedition = "2021"\n\n'
                '[dependencies]\nanstyle-wincon = "3.0.0"\n',
                encoding="utf-8",
            )
            (root / "src").mkdir()
            (root / "src/main.rs").write_text("fn main() {}\n", encoding="utf-8")
            (root / "Cargo.lock").write_text(
                "version = 4\n\n"
                '[[package]]\nname = "anstyle-wincon"\nversion = "3.0.0"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\n\n'
                '[[package]]\nname = "demo"\nversion = "0.9.6"\n'
                'dependencies = [\n "anstyle-wincon",\n]\n\n'
                '[[package]]\nname = "unrelated"\nversion = "0.9.6"\n',
                encoding="utf-8",
            )
            env = {**os.environ, "CARGO_HOME": str(empty_cargo_home)}
            self._run_bump(root, env=env)
            lock = (root / "Cargo.lock").read_text(encoding="utf-8")
            self.assertIn('name = "demo"\nversion = "0.10.0"', lock)
            self.assertIn('name = "anstyle-wincon"\nversion = "3.0.0"', lock)
            self.assertIn('name = "unrelated"\nversion = "0.9.6"', lock)

    def test_makefile_wires_bump_target(self):
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("\nbump:", makefile)
        self.assertIn("tools/bump.py", makefile)


if __name__ == "__main__":
    unittest.main()
