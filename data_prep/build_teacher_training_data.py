#!/usr/bin/env python3
"""
Build fire-focused teacher_training_data.json (Phase 2 Qwen teacher).

Mix (default targets; pools cap actual draws):
  A) Detectium real VQA train — full detectium_llavamod_real_full_train.json
  B) Detectium bbox — detectium_bbox_synthetic2k_nonfire3k.json (2k syn + 3k non-fire)
  C) mix665k short description — single-turn, no CJK, coco/VG_100K only
  D) mix665k bbox format — single-turn bbox prompts, coco only (~2.4k available)
  E) mix665k simple VQA — single-turn, non-bbox, non-describe, coco/VG_100K

Requires FIRE_DATA_ROOT with coco/, vg/, real_fire/, real_non_fire/, stable_diff_v15/.
Point image paths in the source JSON files at files under FIRE_DATA_ROOT.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
import os

# --- paths ---
ROOT = Path(os.environ["FIRE_DATA_ROOT"]).resolve()
DETECTIUM_ROOT = Path(__file__).resolve().parents[1] / "detectioumfire"

MIX_PATH = ROOT / "llava_v1_5_mix665k.json"
OUT_PATH = ROOT / "teacher_training_data.json"
DETECTIUM_TRAIN = DETECTIUM_ROOT / "detectium_llavamod_real_full_train.json"
BBOX_JSON = DETECTIUM_ROOT / "detectium_bbox_synthetic2k_nonfire3k.json"

RNG_SEED = 42

# Block targets (see module docstring)
N_DESC = 12_000
N_MIX_BBOX = 7_500  # capped by pool size (~2,409 on coco single-turn)
N_SIMPLE_VQA = 3_000

BBOX_RE = re.compile(
    r"bounding box|provide.*bounding|coordinate of the region|coordinates for region",
    re.I,
)
DESC_RE = re.compile(
    r"describe|detail|what do you see|explain the visual|render a clear|concise summary",
    re.I,
)
WHY_RE = re.compile(r"\bwhy\b|step by step|chain of thought", re.I)

# Only image sources we have on disk (COCO + VG_100K downloaded)
IMAGE_PREFIXES = ("coco/train2017/", "vg/VG_100K/")


def _has_cjk(s: str) -> bool:
    for ch in s:
        o = ord(ch)
        if (
            0x4E00 <= o <= 0x9FFF
            or 0x3400 <= o <= 0x4DBF
            or 0x3000 <= o <= 0x303F
            or 0x3040 <= o <= 0x30FF
            or 0xAC00 <= o <= 0xD7AF
        ):
            return True
    return False


def _conversation_blob(rec: dict) -> str:
    return "\n".join((t.get("value") or "") for t in (rec.get("conversations") or []))


def _is_single_turn(rec: dict) -> bool:
    return len(rec.get("conversations") or []) == 2


def _human_text(rec: dict) -> str:
    for t in rec.get("conversations") or []:
        if t.get("from") == "human":
            return t.get("value") or ""
    return ""


def _image_ok(img: str) -> bool:
    return any(img.startswith(p) for p in IMAGE_PREFIXES)


def _is_description_row(rec: dict) -> bool:
    img = rec.get("image") or ""
    if not img or not _is_single_turn(rec) or not _image_ok(img):
        return False
    if _has_cjk(_conversation_blob(rec)):
        return False
    h = _human_text(rec)
    if BBOX_RE.search(h):
        return False
    return bool(DESC_RE.search(h))


def _is_mix_bbox_row(rec: dict) -> bool:
    img = rec.get("image") or ""
    if not img or not _is_single_turn(rec):
        return False
    if not img.startswith("coco/train2017/"):
        return False
    return bool(BBOX_RE.search(_human_text(rec)))


def _is_simple_vqa_row(rec: dict) -> bool:
    img = rec.get("image") or ""
    if not img or not _is_single_turn(rec) or not _image_ok(img):
        return False
    if _has_cjk(_conversation_blob(rec)):
        return False
    h = _human_text(rec)
    if BBOX_RE.search(h) or DESC_RE.search(h) or WHY_RE.search(h):
        return False
    return True


def _sample(pool: list[dict], n: int, rng: random.Random, name: str) -> list[dict]:
    if len(pool) < n:
        print(
            f"  WARNING: {name} pool has {len(pool):,} < target {n:,}; using all available.",
            flush=True,
        )
        n = len(pool)
    picked = rng.sample(pool, n)
    print(f"  Added {name}: {n:,}", flush=True)
    return picked


def _verify_vision_paths(records: list[dict], image_root: Path) -> tuple[int, int]:
    missing = 0
    vision = 0
    for rec in records:
        img = rec.get("image")
        if not img:
            continue
        vision += 1
        if not (image_root / img).is_file():
            missing += 1
    return vision, missing


def main() -> None:
    rng = random.Random(RNG_SEED)
    out: list[dict] = []

    print("Loading mix665k…", flush=True)
    mix = json.loads(MIX_PATH.read_text(encoding="utf-8"))

    desc_pool = [r for r in mix if _is_description_row(r)]
    bbox_pool = [r for r in mix if _is_mix_bbox_row(r)]
    vqa_pool = [r for r in mix if _is_simple_vqa_row(r)]
    print(
        f"  Pools — description: {len(desc_pool):,}, "
        f"mix bbox (coco single-turn): {len(bbox_pool):,}, "
        f"simple VQA: {len(vqa_pool):,}",
        flush=True,
    )

    print("Block C — mix665k descriptions…", flush=True)
    out.extend(_sample(desc_pool, N_DESC, rng, "mix665k_description"))

    print("Block D — mix665k bbox format…", flush=True)
    out.extend(_sample(bbox_pool, N_MIX_BBOX, rng, "mix665k_bbox"))

    print("Block E — simple COCO/VG VQA…", flush=True)
    out.extend(_sample(vqa_pool, N_SIMPLE_VQA, rng, "mix665k_simple_vqa"))

    print("Block A — Detectium real VQA train…", flush=True)
    det = json.loads(DETECTIUM_TRAIN.read_text(encoding="utf-8"))
    out.extend(det)
    print(f"  Added detectium train: {len(det):,}", flush=True)

    print("Block B — Detectium bbox + non-fire…", flush=True)
    if not BBOX_JSON.is_file():
        raise SystemExit(
            f"Missing {BBOX_JSON}. Run:\n"
            f"  python3 {DETECTIUM_ROOT / 'build_detectium_bbox_synthetic2k_nonfire3k.py'}"
        )
    bbox_det = json.loads(BBOX_JSON.read_text(encoding="utf-8"))
    out.extend(bbox_det)
    print(f"  Added detectium bbox: {len(bbox_det):,}", flush=True)

    print(f"Writing {OUT_PATH} ({len(out):,} records)…", flush=True)
    OUT_PATH.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    sz_gb = OUT_PATH.stat().st_size / (1024**3)
    print(f"Wrote ~{sz_gb:.2f} GiB", flush=True)

    vision, missing = _verify_vision_paths(out, ROOT)
    if missing:
        print(
            f"WARNING: {missing:,} / {vision:,} vision paths missing under {ROOT}. "
            "Check the image layout under FIRE_DATA_ROOT.",
            flush=True,
        )
    else:
        print(f"Verified {vision:,} vision paths under {ROOT}.", flush=True)

    # Summary
    print("\nComposition (concat order):", flush=True)
    print("  mix665k description → mix665k bbox → mix665k simple VQA → Detectium train → Detectium bbox", flush=True)
    print(f"  TOTAL: {len(out):,}", flush=True)


if __name__ == "__main__":
    main()
