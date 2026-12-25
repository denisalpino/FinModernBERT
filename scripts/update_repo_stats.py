from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

REPO = os.environ.get("GITHUB_REPO", "denisalpino/FinModernBERT")
HF_MODEL = os.environ.get("HF_MODEL", "denisalpino/FinModernBERT-embed")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")

OUT_DIR = Path("assets")
JSON_PATH = OUT_DIR / "stats.json"
SVG_LIGHT = OUT_DIR / "repo_stats_light.svg"
SVG_DARK = OUT_DIR / "repo_stats_dark.svg"

MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)

THEMES = {
    "light": {
        "bg": "#FFFFFF",
        "outer_border": "#E2E8F0",
        "tile_bg": "#F8FAFC",
        "tile_border": "#E2E8F0",
        "title": "#0F172A",
        "muted": "#64748B",
        "dot": "#16A34A",
        "accents": ("#1B4965", "#B45309", "#9E1F32", "#3F3789", "#475569"),
    },
    "dark": {
        "bg": "#0D1117",
        "outer_border": "#30363D",
        "tile_bg": "#161B22",
        "tile_border": "#30363D",
        "title": "#F1F5F9",
        "muted": "#8B949E",
        "dot": "#3FB950",
        "accents": ("#5FA8D3", "#E8A85C", "#E07A5F", "#989BD6", "#94A3B8"),
    },
}


def fetch_json(url: str, headers: dict[str, str] | None = None) -> dict:
    req_headers = {"User-Agent": "FinModernBERT-stats-bot"}
    if headers:
        req_headers.update(headers)
    req = Request(url, headers=req_headers)
    with urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fmt_num(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def fmt_size(kb: int) -> str:
    if kb >= 1024 * 1024:
        return f"{kb / (1024 * 1024):.2f} GB"
    if kb >= 1024:
        return f"{kb / 1024:.1f} MB"
    return f"{kb} KB"


def collect_metrics() -> dict:
    gh_headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        gh_headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    gh = fetch_json(f"https://api.github.com/repos/{REPO}", headers=gh_headers)
    hf = fetch_json(f"https://huggingface.co/api/models/{HF_MODEL}")

    pushed_raw = gh.get("pushed_at", "")
    if pushed_raw:
        dt = datetime.fromisoformat(pushed_raw.replace("Z", "+00:00"))
        push_short = f"{dt.day} {MONTHS[dt.month - 1]}"
        push_year = str(dt.year)
    else:
        push_short, push_year = "—", ""

    license_info = gh.get("license") or {}
    license_id = license_info.get("spdx_id") or "Apache-2.0"
    if license_id == "NOASSERTION":
        license_id = "Apache-2.0"

    return {
        "stars": int(gh.get("stargazers_count", 0)),
        "forks": int(gh.get("forks_count", 0)),
        "size_kb": int(gh.get("size", 0)),
        "default_branch": str(gh.get("default_branch", "main")),
        "push_short": push_short,
        "push_year": push_year,
        "license": str(license_id),
        "hf_downloads_30d": int(hf.get("downloads", 0)),
        "hf_likes": int(hf.get("likes", 0)),
    }


def render_svg(metrics: dict, theme_name: str, updated_str: str) -> str:
    t = THEMES[theme_name]
    cards = [
        ("GITHUB STARS", fmt_num(metrics["stars"]), f"{fmt_num(metrics['forks'])} forks"),
        ("HF DOWNLOADS", fmt_num(metrics["hf_downloads_30d"]), "rolling 30 days"),
        ("HF LIKES", fmt_num(metrics["hf_likes"]), "FinModernBERT-embed"),
        ("LAST PUSH", metrics["push_short"], f"{metrics['push_year']} · {metrics['default_branch']}"),
        ("REPO SIZE", fmt_size(metrics["size_kb"]), f"{metrics['license']} · Python"),
    ]

    tile_w = 164
    gap = 12
    tile_y = 40
    tile_h = 92
    tiles_svg: list[str] = []

    for i, ((label, value, sub), accent) in enumerate(zip(cards, t["accents"])):
        tx = 16 + i * (tile_w + gap)
        tiles_svg.append(
            f'<g>'
            f'<rect x="{tx}" y="{tile_y}" width="{tile_w}" height="{tile_h}" rx="10" '
            f'fill="{t["tile_bg"]}" stroke="{t["tile_border"]}" stroke-width="1"/>'
            f'<rect x="{tx + 14}" y="{tile_y + 10}" width="22" height="3" rx="1.5" fill="{accent}"/>'
            f'<text x="{tx + 14}" y="{tile_y + 29}" font-size="10" font-weight="700" '
            f'letter-spacing="0.7" fill="{t["muted"]}">{escape(label)}</text>'
            f'<text x="{tx + 14}" y="{tile_y + 61}" font-size="25" font-weight="700" '
            f'fill="{t["title"]}">{escape(value)}</text>'
            f'<text x="{tx + 14}" y="{tile_y + 79}" font-size="10.5" '
            f'fill="{t["muted"]}">{escape(sub)}</text>'
            f'</g>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="148" viewBox="0 0 900 148" '
        f'role="img" aria-label="Live repository and model telemetry for FinModernBERT">'
        f'<style>'
        f'text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Helvetica, Arial, sans-serif; }}'
        f'</style>'
        f'<rect x="0.5" y="0.5" width="899" height="147" rx="14" '
        f'fill="{t["bg"]}" stroke="{t["outer_border"]}" stroke-width="1"/>'
        f'<circle cx="23" cy="21" r="3.5" fill="{t["dot"]}"/>'
        f'<text x="34" y="24.5" font-size="10.5" font-weight="700" letter-spacing="0.8" '
        f'fill="{t["muted"]}">LIVE REPOSITORY &amp; MODEL TELEMETRY</text>'
        f'<text x="884" y="24.5" font-size="10" text-anchor="end" '
        f'fill="{t["muted"]}">Updated {escape(updated_str)} · Auto via GitHub Actions</text>'
        + "".join(tiles_svg)
        + "</svg>\n"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = collect_metrics()

    if JSON_PATH.exists() and SVG_LIGHT.exists() and SVG_DARK.exists():
        prev = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        if prev == metrics:
            print("Metrics unchanged; skipping SVG rewrite.")
            return

    updated_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    JSON_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    SVG_LIGHT.write_text(render_svg(metrics, "light", updated_str), encoding="utf-8")
    SVG_DARK.write_text(render_svg(metrics, "dark", updated_str), encoding="utf-8")
    print(f"Updated telemetry: {metrics}")


if __name__ == "__main__":
    main()