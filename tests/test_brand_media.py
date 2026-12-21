"""static checks for brand-identity icons, OLED CSS tokens, and make media artifacts."""

import pathlib
import re
import struct
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MEDIA_DIR = ROOT / "docs/media"
ICON_SVG = MEDIA_DIR / "icon.svg"
ICON_MONO_SVG = MEDIA_DIR / "icon-mono.svg"
HERO_WEBP = MEDIA_DIR / "hero.webp"
MAX_ICON_BYTES = 10 * 1024
MAX_HERO_BYTES = 500 * 1024
LOCAL_PATH = re.compile(r"/(?:home|Users)/")


def webp_dimensions(data: bytes) -> tuple[int, int]:
    """parse width and height from a RIFF WEBP VP8/VP8L/VP8X header."""
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError("not a RIFF WEBP image")
    chunk = data[12:16]
    if chunk == b"VP8X":
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk == b"VP8 ":
        w, h = struct.unpack_from("<HH", data, 26)
        return w & 0x3FFF, h & 0x3FFF
    if chunk == b"VP8L":
        bits = struct.unpack_from("<I", data, 21)[0]
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    raise ValueError(f"unsupported WEBP chunk {chunk!r}")


class BrandMediaTest(unittest.TestCase):
    def test_color_and_mono_icons_exist_and_meet_hygiene(self):
        for path in (ICON_SVG, ICON_MONO_SVG):
            self.assertTrue(path.is_file(), f"missing {path}")
            raw = path.read_bytes()
            self.assertLessEqual(len(raw), MAX_ICON_BYTES, f"{path} exceeds 10 KB")
            text = raw.decode("utf-8")
            self.assertTrue(text.isascii(), f"{path} must be ASCII only")
            self.assertIn('viewBox="0 0 48 48"', text)
            self.assertNotIn("<text", text)
            self.assertNotIn("<image", text)
            self.assertNotIn("feGaussianBlur", text)

        color = ICON_SVG.read_text(encoding="utf-8")
        self.assertIn("#facc15", color)
        mono = ICON_MONO_SVG.read_text(encoding="utf-8")
        self.assertIn('fill="none"', mono)
        self.assertIn('stroke="currentColor"', mono)

    def test_hero_webp_exists_with_target_size_and_budget(self):
        self.assertTrue(HERO_WEBP.is_file(), "missing docs/media/hero.webp (run make media)")
        raw = HERO_WEBP.read_bytes()
        self.assertLessEqual(len(raw), MAX_HERO_BYTES, "hero.webp exceeds 500 KB budget")
        self.assertEqual(webp_dimensions(raw), (1280, 800))

    def test_web_uis_wire_svg_favicon_and_brand_tokens(self):
        for rel in ("src/preview/index.html", "src/label/index.html"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), f"{rel} must be ASCII only")
            self.assertIn('href="/favicon.svg"', text, f"{rel} missing svg favicon link")
            self.assertIn('href="/favicon.png"', text, f"{rel} must retain png favicon fallback")
            self.assertIn("--bg: #09090b", text, f"{rel} missing --bg OLED token")
            self.assertIn("--surface: #121215", text, f"{rel} missing --surface OLED token")
            self.assertIn("--accent: #facc15", text, f"{rel} missing amber --accent token")
            self.assertIn("--radius: 14px", text, f"{rel} missing golden-ratio radius token")

    def test_makefile_wires_deterministic_media_target(self):
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertRegex(
            makefile, r"(?m)^media:.*\bbuild\b", "Makefile media: must depend on build"
        )
        self.assertIn("tools/capture_media.py", makefile)
        script = ROOT / "tools/capture_media.py"
        self.assertTrue(script.is_file(), "missing tools/capture_media.py")
        text = script.read_text(encoding="utf-8")
        self.assertTrue(text.isascii(), "capture_media.py must be ASCII only")
        self.assertIsNone(LOCAL_PATH.search(text), "capture_media.py must not contain local paths")
        self.assertIn("target/release/metermate", text)
        self.assertIn("src/preview/index.html", text)
        self.assertIn("tools/media-fixture.jpg", text)
        self.assertNotIn("street.jpg", text, "must use fictional media-fixture.jpg, not street.jpg")
        self.assertNotIn("build_fixture_html", text, "must capture real web UI, not mock HTML")
        self.assertTrue((ROOT / "tools/media-fixture.jpg").is_file())

    def test_readme_matches_repo_standards_funnel(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(readme.isascii(), "README.md must be ASCII only")
        self.assertIsNone(LOCAL_PATH.search(readme), "README.md must not contain local paths")
        lines = readme.splitlines()
        self.assertLessEqual(len(lines), 160, "README.md should stay concise (~80-150 lines)")
        self.assertIn('<img src="docs/media/icon.svg" alt="" width="40">', lines[0])
        self.assertIn(
            "![metermate dark OLED annotated detection frame](docs/media/hero.webp)", readme
        )
        self.assertIn("status: active | tags: hardware, ai", readme)
        self.assertIn("reap install github.com/khimaros/metermate", readme)
        headings = [
            m.group(1).strip() for line in lines if (m := re.match(r"^##\s+(.+?)\s*$", line))
        ]
        self.assertEqual(
            headings,
            ["features", "quick start", "usage", "architecture", "development"],
        )
        for raw_link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme):
            target = raw_link.split("#", 1)[0].split("?", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            self.assertTrue((ROOT / target).exists(), f"broken README link: {raw_link}")


if __name__ == "__main__":
    unittest.main()
