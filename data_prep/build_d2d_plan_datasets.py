#!/usr/bin/env python3
"""
Build JSON files for D2D Plans 1–4 under FIRE_DATA_ROOT.

Outputs (IMAGE_FOLDER = this directory):
  plan1_d2d_smoke_2k.json              — Plan 1: 2k stratified Detectium sample
  plan2_d2d_detectium_train.json       — Plan 2: full Detectium train (13,077)
  plan3_d2d_nonbbox_mix.json           — Plan 3: teacher mix minus bbox rows
  dense2dense_fire_nonbbox_v1.json     — Plan 4 v1 (legacy; label-derived alarm wording)
  dense2dense_fire_nonbbox_v2.json     — Plan 4 v2 (multi-query + mix665k; archived)
  dense2dense_fire_nonbbox_v3.json     — Plan 4 v3 (Detectium-only; aligned prompts/answers)
  dense2dense_fire_nonbbox_v4.json     — Plan 4 v4 (val-aligned multitask; fire_prompt labels)

Plan 5 reuses the winning Plan 3 or Plan 4 JSON — no separate file.

Run:
  python3 build_d2d_plan_datasets.py
"""
from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
import os

ROOT = Path(os.environ["FIRE_DATA_ROOT"]).resolve()
DETECTIUM_ROOT = Path(__file__).resolve().parents[1] / "detectioumfire"

MIX_PATH = ROOT / "llava_v1_5_mix665k.json"
TEACHER_PATH = ROOT / "teacher_training_data.json"
DETECTIUM_TRAIN = DETECTIUM_ROOT / "detectium_llavamod_real_full_train.json"

OUT_PLAN1 = ROOT / "plan1_d2d_smoke_2k.json"
OUT_PLAN2 = ROOT / "plan2_d2d_detectium_train.json"
OUT_PLAN3 = ROOT / "plan3_d2d_nonbbox_mix.json"
OUT_PLAN4 = ROOT / "dense2dense_fire_nonbbox_v1.json"
OUT_PLAN4_V2 = ROOT / "dense2dense_fire_nonbbox_v2.json"
OUT_PLAN4_V3 = ROOT / "dense2dense_fire_nonbbox_v3.json"
OUT_PLAN4_V4 = ROOT / "dense2dense_fire_nonbbox_v4.json"

RNG_SEED = 42
PLAN1_N = 2_000
PLAN4_N_DESC = 8_000
PLAN4_N_VQA = 3_000
PLAN4_DESC_MIN_WORDS = 20
PLAN4_VQA_MIN_WORDS = 3

BBOX_RE = re.compile(
    r"bounding box|provide.*bounding|coordinate of the region|coordinates for region|\bbbox\b",
    re.I,
)
COORD_RE = re.compile(r"\[\s*0?\.\d+\s*,\s*0?\.\d+")
DESC_RE = re.compile(
    r"describe|detail|what do you see|explain the visual|render a clear|concise summary",
    re.I,
)
WHY_RE = re.compile(r"\bwhy\b|step by step|chain of thought", re.I)
MCQ_RE = re.compile(
    r"Answer with the option|option's letter|given choices|\bA\.\s|\bB\.\s|\bC\.\s|\bD\.\s|best be described",
    re.I,
)
REGION_RE = re.compile(r"for this region|this region:", re.I)
IMAGE_PREFIXES = ("coco/train2017/", "vg/VG_100K/")

PROMPT_DETECT = (
    "<image>\nIs there visible fire or smoke in this image? "
    "Answer Yes or No first, then explain briefly."
)
PROMPT_SEVERITY = (
    "<image>\nWhat is happening in the scene, and how severe is the fire risk?"
)
# v3: every prompt explicitly asks for Yes/No first (detect / severity / alarm).
PROMPT_SEVERITY_V3 = (
    "<image>\nIs active fire or dangerous smoke visible in this image? "
    "Answer Yes or No first, then describe what is happening and how severe the fire risk is."
)
PROMPT_ALARM_V1 = (
    "<image>\nShould this image trigger a fire alarm, monitoring only, or no action? "
    "Explain briefly."
)
PROMPT_ALARM = (
    "<image>\nFirst state whether visible fire is present using Yes or No. "
    "Then recommend one action: fire alarm, monitoring only, or no action. "
    "Explain briefly."
)

# Severity tiers for fire alarm answers (third prompt).
ALARM_TIER_ALARM = "alarm"
ALARM_TIER_MONITORING = "monitoring"
ALARM_TIER_NO_ACTION = "no_action"

# fire_type fallback when text lacks explicit risk labels
LOW_RISK_FIRE_TYPES = frozenset(
    {
        "Indoor_candle_fire",
        "Indoor_lighter_flame",
        "Indoor_matches_flame",
        "Indoor_stove_fire",
        "cooking_fire_no_risk",
        "Outddor_camp_fire",
    }
)
HIGH_RISK_FIRE_TYPES = frozenset(
    {
        "Outdoor_house_fire",
        "Outdoor_forest_fire",
        "Outdoor_car_fire",
        "gas_tank_fires",
        "Outdoor_ship_fire",
        "Outdoor_plane_fire",
        "Outdoor_burning_debris",
        "Outdoor_trash_bin_fire",
        "Indoor_electrical_fire",
    }
)

# Ordered patterns — first match wins (most specific first).
_SEVERITY_RULES: tuple[tuple[str, str], ...] = (
    (ALARM_TIER_NO_ACTION, r"controlled fire\s*\(\s*no risk\s*\)|\(no risk\)|no immediate risk|posing no risk|negligible risk"),
    (ALARM_TIER_ALARM, r"severe fire\s*\(\s*high risk\s*\)|high risk\)|high-risk|severely on fire|rapidly spreading|engulfing|uncontrolled|out of control"),
    (ALARM_TIER_MONITORING, r"minor fire\s*\(\s*low risk\s*\)|low risk\)|minor fire risk|minor risk"),
    (ALARM_TIER_MONITORING, r"moderate fire\s*\(\s*medium risk\s*\)|medium risk\)|moderate fire risk|moderate risk|moderate fire"),
    (ALARM_TIER_NO_ACTION, r"controlled fire|controlled flame|controlled\b"),
    (ALARM_TIER_ALARM, r"\bsevere\b|high risk|dangerous|life.?threat|emergency"),
    (ALARM_TIER_MONITORING, r"\bmoderate\b|medium risk|\bminor\b|low risk"),
)

ACTION_LABEL = {
    ALARM_TIER_ALARM: "fire alarm",
    ALARM_TIER_MONITORING: "monitoring only",
    ALARM_TIER_NO_ACTION: "no alarm action",
}

RISK_CLAUSE = {
    ALARM_TIER_NO_ACTION: "low because the fire appears controlled or contained",
    ALARM_TIER_MONITORING: "moderate and may require attention if conditions worsen",
    ALARM_TIER_ALARM: "high because the fire appears severe or uncontrolled",
}

NON_FIRE_ANSWERS_V1 = {
    "detect": (
        "No. There are no visible flames or clear smoke indicating an active fire in this image."
    ),
    "severity": (
        "No. This appears to be a non-fire scene. The fire risk appears low because "
        "there are no visible flames, clear smoke, or burning materials."
    ),
    "alarm": (
        "No. This should not trigger a fire alarm because there is no clear visual evidence "
        "of active fire or dangerous smoke. Normal monitoring is sufficient."
    ),
}

NON_FIRE_ANSWERS = {
    "detect": NON_FIRE_ANSWERS_V1["detect"],
    "severity": NON_FIRE_ANSWERS_V1["severity"],
    "alarm": (
        "No. Fire is not visible. Recommended action: no action or normal monitoring because "
        "there is no clear evidence of active flames or dangerous smoke."
    ),
}

NON_FIRE_ANSWERS_V3 = {
    "detect": NON_FIRE_ANSWERS["detect"],
    "severity": NON_FIRE_ANSWERS["severity"],
    "alarm": NON_FIRE_ANSWERS["alarm"],
}

# Plan 4 v4 — exact Detectium val prompt wording (train/eval aligned).
# Fire labels: Yes. + fire_prompt body from detectium train (same as fire_prompts.json).
FIRE_PROMPTS_V4: tuple[str, ...] = (
    "Carefully analyze the image for signs of fire or smoke.",
    "What is burning, where is it happening, and how severe is the fire?",
    "Describe the fire scene and estimate risk level.",
    "Provide a concise fire-focused description of this image.",
)
NON_FIRE_PROMPTS_V4: tuple[str, ...] = (
    "Carefully analyze the image for signs of fire or smoke.",
    "Check this scene for signs of fire, flame, or smoke.",
    "Is there any evidence of active fire in this image? Explain briefly.",
)
NON_FIRE_GPT_V4 = (
    "No. This is a non-fire scene. No visible flames or clear smoke indicating an active fire are present."
)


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


def _gpt_text(rec: dict) -> str:
    for t in rec.get("conversations") or []:
        if t.get("from") == "gpt":
            return (t.get("value") or "").strip()
    return ""


def _word_count_gpt(rec: dict) -> int:
    return len(_gpt_text(rec).split())


def _capitalize_first(text: str) -> str:
    if not text:
        return text
    return text[0].upper() + text[1:]


def _image_ok(img: str) -> bool:
    return any(img.startswith(p) for p in IMAGE_PREFIXES)


def _is_description_row(rec: dict, *, strict: bool = False) -> bool:
    img = rec.get("image") or ""
    if not img or not _is_single_turn(rec) or not _image_ok(img):
        return False
    if _has_cjk(_conversation_blob(rec)):
        return False
    h = _human_text(rec)
    if BBOX_RE.search(h):
        return False
    if not DESC_RE.search(h):
        return False
    if strict:
        if MCQ_RE.search(_conversation_blob(rec)):
            return False
        if _word_count_gpt(rec) < PLAN4_DESC_MIN_WORDS:
            return False
    return True


def _is_simple_vqa_row(rec: dict, *, strict: bool = False) -> bool:
    img = rec.get("image") or ""
    if not img or not _is_single_turn(rec) or not _image_ok(img):
        return False
    if _has_cjk(_conversation_blob(rec)):
        return False
    h = _human_text(rec)
    if BBOX_RE.search(h) or DESC_RE.search(h) or WHY_RE.search(h):
        return False
    if COORD_RE.search(h) or REGION_RE.search(h):
        return False
    if strict:
        if MCQ_RE.search(_conversation_blob(rec)):
            return False
        if _word_count_gpt(rec) < PLAN4_VQA_MIN_WORDS:
            return False
    return True


def _is_bbox_row(rec: dict) -> bool:
    img = rec.get("image") or ""
    blob = _conversation_blob(rec)
    if img.startswith("stable_diff_v15/"):
        return True
    if BBOX_RE.search(blob):
        return True
    if COORD_RE.search(blob) or REGION_RE.search(blob):
        return True
    meta = rec.get("meta") or {}
    if meta.get("split_source") == "detectium_bbox":
        return True
    if "bbox" in (rec.get("id") or "").lower() and "non_fire" not in img:
        pass
    return False


def _is_fire_row(rec: dict) -> bool:
    return _gpt_text(rec).startswith("Yes.")


def _strip_yes_no_prefix(text: str) -> str:
    t = text.strip()
    if t.startswith("Yes."):
        return t[4:].strip()
    if t.startswith("No."):
        return t[3:].strip()
    return t


def _lowercase_first(text: str) -> str:
    if not text:
        return text
    return text[0].lower() + text[1:]


def _classify_fire_severity(original_gpt: str, meta: dict | None = None) -> str:
    """Map Detectium fire label → alarm / monitoring / no_action."""
    text = original_gpt.lower()
    for tier, pattern in _SEVERITY_RULES:
        if re.search(pattern, text, re.I):
            return tier

    fire_type = (meta or {}).get("fire_type") or ""
    if fire_type in LOW_RISK_FIRE_TYPES:
        return ALARM_TIER_NO_ACTION
    if fire_type in HIGH_RISK_FIRE_TYPES:
        return ALARM_TIER_ALARM
    if "kitchen" in fire_type.lower():
        return ALARM_TIER_MONITORING
    if fire_type.startswith("Outdoor_"):
        return ALARM_TIER_ALARM
    if fire_type.startswith("Indoor_"):
        return ALARM_TIER_MONITORING
    return ALARM_TIER_MONITORING


def _fire_severity_answer_v1(original_gpt: str) -> str:
    body = _strip_yes_no_prefix(original_gpt)
    if not body:
        return "Yes. Visible fire or smoke is present in the scene, indicating elevated fire risk."
    if original_gpt.startswith("Yes."):
        return f"Yes. {body}"
    return original_gpt


def _fire_alarm_answer_v1(original_gpt: str, meta: dict | None = None) -> str:
    body = _strip_yes_no_prefix(original_gpt)
    if not body:
        body = "visible flames or smoke are present in the scene."
    else:
        body = _lowercase_first(body)
    tier = _classify_fire_severity(original_gpt, meta)
    if tier == ALARM_TIER_ALARM:
        opener = "Yes. This should trigger a fire alarm because "
    elif tier == ALARM_TIER_MONITORING:
        opener = "Yes. Monitoring only is appropriate because "
    else:
        opener = "Yes. No alarm action is required because "
    return f"{opener}{body}"


def _fire_detect_answer_v1(original_gpt: str) -> str:
    gpt = original_gpt.strip()
    if gpt.startswith("Yes.") or gpt.startswith("No."):
        if len(gpt) > 4:
            return gpt
    return _fire_severity_answer_v1(original_gpt)


def _fire_detect_answer_v2(original_gpt: str) -> str:
    body = _strip_yes_no_prefix(original_gpt)
    if not body:
        return "Yes. Visible flames or smoke are present in the image, indicating an active fire."
    return f"Yes. Visible fire is present in the image. The scene shows {_lowercase_first(body)}"


def _fire_severity_answer_v2(original_gpt: str, meta: dict | None = None) -> str:
    tier = _classify_fire_severity(original_gpt, meta)
    body = _strip_yes_no_prefix(original_gpt)
    if not body:
        return f"Yes. Visible fire or smoke is present. The fire risk appears {RISK_CLAUSE[tier]}."
    scene = _capitalize_first(body)
    if not scene.endswith("."):
        scene += "."
    return f"Yes. {scene} The fire risk appears {RISK_CLAUSE[tier]}."


def _fire_severity_answer_v3(original_gpt: str, meta: dict | None = None) -> str:
    """Yes/No-first severity answer (v3 prompt asks for Yes or No first)."""
    return _fire_severity_answer_v2(original_gpt, meta)


def _fire_alarm_answer_v2(original_gpt: str, meta: dict | None = None) -> str:
    tier = _classify_fire_severity(original_gpt, meta)
    body = _strip_yes_no_prefix(original_gpt)
    action = ACTION_LABEL[tier]
    if not body:
        reason = "Visible flames or smoke are present in the scene."
    else:
        reason = _capitalize_first(_lowercase_first(body))
        if not reason.endswith("."):
            reason += "."
    return f"Yes. Fire is present. Recommended action: {action}. {reason}"


def _fire_severity_answer(original_gpt: str, meta: dict | None = None, *, version: str = "v2") -> str:
    if version == "v1":
        return _fire_severity_answer_v1(original_gpt)
    if version == "v3":
        return _fire_severity_answer_v3(original_gpt, meta)
    return _fire_severity_answer_v2(original_gpt, meta)


def _answer_prefix_kind(text: str) -> str:
    t = text.strip().lower()
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no"):
        return "no"
    return "other"


def _prompt_expects_yes_no(human: str, query_type: str, *, version: str) -> bool:
    return query_type in ("detect", "severity", "alarm")


def _answer_prefix_ok(gpt: str, human: str, query_type: str, *, version: str) -> bool:
    expects = _prompt_expects_yes_no(human, query_type, version=version)
    kind = _answer_prefix_kind(gpt)
    if expects:
        return kind in ("yes", "no")
    return kind == "other"


def _fire_alarm_answer(original_gpt: str, meta: dict | None = None, *, version: str = "v2") -> str:
    if version == "v1":
        return _fire_alarm_answer_v1(original_gpt, meta)
    return _fire_alarm_answer_v2(original_gpt, meta)


def _fire_detect_answer(original_gpt: str, *, version: str = "v2") -> str:
    if version == "v1":
        return _fire_detect_answer_v1(original_gpt)
    return _fire_detect_answer_v2(original_gpt)


def _llava_row(row_id: str, image: str, human: str, gpt: str, meta: dict | None = None) -> dict:
    rec = {
        "id": row_id,
        "image": image,
        "conversations": [
            {"from": "human", "value": human},
            {"from": "gpt", "value": gpt},
        ],
    }
    if meta:
        rec["meta"] = meta
    return rec


def _expand_detectium_multiquery(train: list[dict], *, version: str = "v2") -> list[dict]:
    out: list[dict] = []
    alarm_prompt = PROMPT_ALARM_V1 if version == "v1" else PROMPT_ALARM
    if version == "v1":
        non_fire = NON_FIRE_ANSWERS_V1
    elif version == "v3":
        non_fire = NON_FIRE_ANSWERS_V3
    else:
        non_fire = NON_FIRE_ANSWERS

    severity_prompt = PROMPT_SEVERITY_V3 if version == "v3" else PROMPT_SEVERITY

    for rec in train:
        base_id = rec.get("id") or f"row_{len(out)}"
        image = rec["image"]
        meta = copy.deepcopy(rec.get("meta") or {})
        meta["plan4_multiquery"] = True
        meta["plan4_version"] = version
        gpt_orig = _gpt_text(rec)
        is_fire = _is_fire_row(rec)

        if is_fire:
            severity_tier = _classify_fire_severity(gpt_orig, meta)
            answers = {
                "detect": _fire_detect_answer(gpt_orig, version=version if version != "v3" else "v2"),
                "severity": _fire_severity_answer(gpt_orig, meta, version=version),
                "alarm": _fire_alarm_answer(gpt_orig, meta, version=version if version != "v3" else "v2"),
            }
        else:
            severity_tier = None
            answers = non_fire

        for suffix, human in (
            ("detect", PROMPT_DETECT),
            ("severity", severity_prompt),
            ("alarm", alarm_prompt),
        ):
            gpt = answers[suffix]
            if _is_bbox_row({"conversations": [{"value": gpt}]}):
                continue
            if is_fire and not gpt.startswith("Yes."):
                continue
            if not is_fire and not gpt.startswith("No."):
                continue
            if version in ("v2", "v3") and not _answer_prefix_ok(gpt, human, suffix, version=version):
                continue
            m = copy.deepcopy(meta)
            m["query_type"] = suffix
            if is_fire and suffix == "alarm":
                m["alarm_tier"] = severity_tier
            out.append(_llava_row(f"{base_id}_{suffix}", image, human, gpt, m))
    return out


def _sample(pool: list[dict], n: int, rng: random.Random, name: str) -> list[dict]:
    if len(pool) < n:
        print(f"  WARNING: {name} pool {len(pool):,} < {n:,}; using all.", flush=True)
        n = len(pool)
    picked = rng.sample(pool, n)
    print(f"  {name}: {n:,}", flush=True)
    return picked


def _verify(records: list[dict], image_root: Path) -> None:
    missing = 0
    vision = 0
    for rec in records:
        img = rec.get("image")
        if not img:
            continue
        vision += 1
        if not (image_root / img).is_file():
            missing += 1
    if missing:
        print(f"  WARNING: {missing:,} / {vision:,} image paths missing under {image_root}", flush=True)
    else:
        print(f"  Verified {vision:,} image paths.", flush=True)


def _write(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mb = path.stat().st_size / (1024 * 1024)
    print(f"  Wrote {path.name}: {len(records):,} rows (~{mb:.1f} MiB)", flush=True)


def build_plan1(train: list[dict], rng: random.Random) -> list[dict]:
    fire = [r for r in train if _is_fire_row(r)]
    non_fire = [r for r in train if not _is_fire_row(r)]
    n_each = PLAN1_N // 2
    n_fire = min(n_each, len(fire))
    n_non = min(PLAN1_N - n_fire, len(non_fire))
    picked = rng.sample(fire, n_fire) + rng.sample(non_fire, n_non)
    rng.shuffle(picked)
    out = []
    for i, rec in enumerate(picked):
        row = copy.deepcopy(rec)
        row["id"] = f"plan1_{row.get('id', i)}"
        meta = row.get("meta") or {}
        meta["plan"] = "plan1_smoke"
        row["meta"] = meta
        out.append(row)
    return out


def build_plan3(teacher: list[dict]) -> list[dict]:
    out = []
    for rec in teacher:
        if _is_bbox_row(rec):
            continue
        row = copy.deepcopy(rec)
        meta = row.get("meta") or {}
        meta["plan"] = "plan3_nonbbox"
        row["meta"] = meta
        out.append(row)
    return out


def _verify_plan4_alignment(records: list[dict], *, version: str) -> None:
    from collections import Counter

    by_qt: Counter[str] = Counter()
    mismatch = 0
    for rec in records:
        meta = rec.get("meta") or {}
        if not meta.get("plan4_multiquery"):
            continue
        qt = meta.get("query_type") or "?"
        human = _human_text(rec)
        gpt = _gpt_text(rec)
        by_qt[qt] += 1
        if not _answer_prefix_ok(gpt, human, qt, version=version):
            mismatch += 1
    print(f"  Plan 4 {version} alignment: {mismatch:,} mismatches / {sum(by_qt.values()):,} multi-query rows", flush=True)
    for qt in sorted(by_qt):
        print(f"    {qt}: {by_qt[qt]:,}", flush=True)


def build_plan4_v3(train: list[dict]) -> list[dict]:
    """Detectium multi-query only — no mix665k caption/VQA (fixes v2 Yes/No confusion)."""
    print("  Expanding Detectium train × 3 prompts (v3, Detectium-only)…", flush=True)
    out = _expand_detectium_multiquery(train, version="v3")
    print(f"  Detectium multi-query: {len(out):,}", flush=True)
    _verify_plan4_alignment(out, version="v3")
    return out


def _query_type_v4(prompt_text: str) -> str:
    if "burning" in prompt_text or "severe" in prompt_text:
        return "val_object_severity"
    if "Describe the fire scene" in prompt_text:
        return "val_severity"
    if "concise fire-focused" in prompt_text:
        return "val_description"
    if "Check this scene" in prompt_text or "evidence of active fire" in prompt_text:
        return "val_detect"
    if "Carefully analyze" in prompt_text:
        return "val_detect"
    return "val_other"


def _fire_answer_v4(original_gpt: str) -> str:
    body = _strip_yes_no_prefix(original_gpt)
    if not body:
        return "Yes. Visible fire or smoke is present in the image."
    return f"Yes. {body}"


def build_plan4_v4(train: list[dict]) -> list[dict]:
    """Val-aligned multitask: 4 prompts/fire, 3 prompts/non-fire; labels from fire_prompts via train gpt."""
    out: list[dict] = []
    n_fire = n_non = 0
    for rec in train:
        base_id = rec.get("id") or f"row_{len(out)}"
        image = rec["image"]
        meta_base = copy.deepcopy(rec.get("meta") or {})
        meta_base["plan4_multiquery"] = True
        meta_base["plan4_version"] = "v4"
        gpt_orig = _gpt_text(rec)
        is_fire = _is_fire_row(rec)

        if is_fire:
            prompts = FIRE_PROMPTS_V4
            gpt = _fire_answer_v4(gpt_orig)
            n_fire += 1
        else:
            prompts = NON_FIRE_PROMPTS_V4
            gpt = NON_FIRE_GPT_V4
            n_non += 1

        for idx, prompt_text in enumerate(prompts):
            human = f"<image>\n{prompt_text}"
            meta = copy.deepcopy(meta_base)
            meta["query_type"] = _query_type_v4(prompt_text)
            meta["val_prompt"] = prompt_text
            out.append(
                _llava_row(
                    f"{base_id}_p4v4_{idx}",
                    image,
                    human,
                    gpt,
                    meta,
                )
            )

    print(f"  Plan 4 v4: {n_fire:,} fire × {len(FIRE_PROMPTS_V4)} prompts", flush=True)
    print(f"  Plan 4 v4: {n_non:,} non-fire × {len(NON_FIRE_PROMPTS_V4)} prompts", flush=True)
    _verify_plan4_v4(out)
    return out


def _verify_plan4_v4(records: list[dict]) -> None:
    from collections import Counter

    bad = 0
    by_qt: Counter[str] = Counter()
    for rec in records:
        qt = (rec.get("meta") or {}).get("query_type") or "?"
        by_qt[qt] += 1
        gpt = _gpt_text(rec)
        expect_yes = (rec.get("meta") or {}).get("label") == "fire" or gpt.startswith("Yes.")
        if expect_yes:
            if not gpt.startswith("Yes."):
                bad += 1
        elif not gpt.startswith("No."):
            bad += 1
    print(f"  Plan 4 v4 prefix check: {bad:,} bad / {len(records):,}", flush=True)
    for qt in sorted(by_qt):
        print(f"    {qt}: {by_qt[qt]:,}", flush=True)
    if bad:
        raise SystemExit(f"Plan 4 v4 validation failed: {bad} answers missing Yes./No. prefix")


def build_plan4(train: list[dict], mix: list[dict], rng: random.Random, *, version: str = "v2") -> list[dict]:
    strict = version == "v2"
    desc_pool = [r for r in mix if _is_description_row(r, strict=strict)]
    vqa_pool = [r for r in mix if _is_simple_vqa_row(r, strict=strict)]
    print(f"  mix665k pools ({version}) — desc: {len(desc_pool):,}, vqa: {len(vqa_pool):,}", flush=True)

    out: list[dict] = []
    print(f"  Expanding Detectium train × 3 prompts ({version})…", flush=True)
    out.extend(_expand_detectium_multiquery(train, version=version))
    print(f"  Detectium multi-query: {len(out):,}", flush=True)

    print("  Adding mix665k descriptions…", flush=True)
    for i, rec in enumerate(_sample(desc_pool, PLAN4_N_DESC, rng, "descriptions")):
        row = copy.deepcopy(rec)
        row["id"] = f"plan4_desc_{i:06d}_{row.get('id', 'noid')}"
        meta = row.get("meta") or {}
        meta["plan"] = "plan4_multiquery"
        meta["plan4_version"] = version
        meta["block"] = "mix665k_description"
        row["meta"] = meta
        out.append(row)

    print("  Adding mix665k simple VQA…", flush=True)
    for i, rec in enumerate(_sample(vqa_pool, PLAN4_N_VQA, rng, "simple_vqa")):
        row = copy.deepcopy(rec)
        row["id"] = f"plan4_vqa_{i:06d}_{row.get('id', 'noid')}"
        meta = row.get("meta") or {}
        meta["plan"] = "plan4_multiquery"
        meta["plan4_version"] = version
        meta["block"] = "mix665k_simple_vqa"
        row["meta"] = meta
        out.append(row)

    return out


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Build D2D Plan JSON files.")
    p.add_argument(
        "--only",
        choices=("plan4_v4", "all"),
        default="all",
        help="Build only Plan 4 v4 JSON (fast) or all plan files.",
    )
    args = p.parse_args()

    if args.only == "plan4_v4":
        print("Loading Detectium train…", flush=True)
        train = json.loads(DETECTIUM_TRAIN.read_text(encoding="utf-8"))
        print(f"  {len(train):,} rows", flush=True)
        print("\n=== Plan 4 v4: val-aligned multitask (recommended) ===", flush=True)
        plan4_v4 = build_plan4_v4(train)
        _verify(plan4_v4, ROOT)
        _write(OUT_PLAN4_V4, plan4_v4)
        print(f"\nWrote {OUT_PLAN4_V4.name}: {len(plan4_v4):,} rows")
        return

    rng = random.Random(RNG_SEED)

    print("Loading Detectium train…", flush=True)
    train = json.loads(DETECTIUM_TRAIN.read_text(encoding="utf-8"))
    print(f"  {len(train):,} rows", flush=True)

    print("\n=== Plan 1: smoke 2k ===", flush=True)
    plan1 = build_plan1(train, rng)
    _verify(plan1, ROOT)
    _write(OUT_PLAN1, plan1)

    print("\n=== Plan 2: Detectium train ===", flush=True)
    plan2 = []
    for rec in train:
        row = copy.deepcopy(rec)
        meta = row.get("meta") or {}
        meta["plan"] = "plan2_detectium_only"
        row["meta"] = meta
        plan2.append(row)
    _verify(plan2, ROOT)
    _write(OUT_PLAN2, plan2)

    print("\n=== Plan 3: non-bbox mix ===", flush=True)
    teacher = json.loads(TEACHER_PATH.read_text(encoding="utf-8"))
    plan3 = build_plan3(teacher)
    print(f"  Filtered {len(teacher) - len(plan3):,} bbox rows", flush=True)
    _verify(plan3, ROOT)
    _write(OUT_PLAN3, plan3)

    print("\n=== Plan 4 v1: multi-query + mix665k (legacy) ===", flush=True)
    print("Loading mix665k…", flush=True)
    mix = json.loads(MIX_PATH.read_text(encoding="utf-8"))
    plan4_v1 = build_plan4(train, mix, rng, version="v1")
    _verify(plan4_v1, ROOT)
    _write(OUT_PLAN4, plan4_v1)

    print("\n=== Plan 4 v2: multi-query + cleaned mix665k (archived) ===", flush=True)
    plan4_v2 = build_plan4(train, mix, rng, version="v2")
    _verify(plan4_v2, ROOT)
    _write(OUT_PLAN4_V2, plan4_v2)

    print("\n=== Plan 4 v3: Detectium-only multi-query ===", flush=True)
    plan4_v3 = build_plan4_v3(train)
    _verify(plan4_v3, ROOT)
    _write(OUT_PLAN4_V3, plan4_v3)

    print("\n=== Plan 4 v4: val-aligned multitask (recommended) ===", flush=True)
    plan4_v4 = build_plan4_v4(train)
    _verify(plan4_v4, ROOT)
    _write(OUT_PLAN4_V4, plan4_v4)

    print("\n=== Summary ===", flush=True)
    print(f"  Plan 1: {OUT_PLAN1.name} — {len(plan1):,} rows", flush=True)
    print(f"  Plan 2: {OUT_PLAN2.name} — {len(plan2):,} rows", flush=True)
    print(f"  Plan 3: {OUT_PLAN3.name} — {len(plan3):,} rows", flush=True)
    print(f"  Plan 4 v1 (legacy): {OUT_PLAN4.name} — {len(plan4_v1):,} rows", flush=True)
    print(f"  Plan 4 v2 (archived): {OUT_PLAN4_V2.name} — {len(plan4_v2):,} rows", flush=True)
    print(f"  Plan 4 v3 (archived): {OUT_PLAN4_V3.name} — {len(plan4_v3):,} rows", flush=True)
    print(f"  Plan 4 v4 (recommended): {OUT_PLAN4_V4.name} — {len(plan4_v4):,} rows", flush=True)
    print("  Plan 5: reuse best of Plan 3 or Plan 4 JSON", flush=True)


if __name__ == "__main__":
    main()
