#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Prepare FastVideo FastH3 Omni 8-Step-V1 for the NPU vLLM-Omni runtime.

Runs the complete 7.5.1 flow with one command: preflight checks, layout
conversion, numerical verification, config merge, model_index/component
assembly and final contract validation.

Usage:
    python3 prepare_fasth3_omni_8step.py
    python3 prepare_fasth3_omni_8step.py --models /path/to/models
    python3 prepare_fasth3_omni_8step.py --source ... --base-model ... --output ...
    python3 prepare_fasth3_omni_8step.py --verify-only
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
BASE_SCHEDULE = [0.999, 0.874, 0.749, 0.624, 0.5, 0.375, 0.25, 0.125, 0.0]
SIGMA_SHIFT_SCALES = {"video": 12.0, "audio": 3.0}
COMPONENTS = ("text_encoder", "tokenizer", "processor", "video_vae", "audio_vae")
SCHEDULERS = ("scheduler", "audio_scheduler")

EXPECTED_SPARSITY = 0.9
EXPECTED_STEPS = 8
EXPECTED_GATES = 50
EXPECTED_HEADS = 56
EXPECTED_HEAD_DIM = 128
EXPECTED_LAYERS = 50

INDEX_CANDIDATES = (
    "diffusion_pytorch_model.safetensors.index.json",
    "model.safetensors.index.json",
)
OUTPUT_INDEX_NAME = "model.safetensors.index.json"
GATES_NAME = "model-gates.safetensors"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="One-shot conversion/assembly/validation for FastH3 Omni 8-Step-V1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--models",
        default=os.environ.get("MODELS", "/docker/w00889129/models"),
        help="models root (default: $MODELS or /docker/w00889129/models)",
    )
    p.add_argument("--source", default=None, help="Omni source dir (default: <models>/FastVideo-FastH3-Omni-8-Step-V1)")
    p.add_argument("--base-model", default=os.environ.get("BASE_DIR"), help="base H3 dir (default: <models>/MiniMax-H3)")
    p.add_argument("--output", default=None, help="output FL2VA/Ref2VA dir (default: <models>/FastH3-Omni-8-Step-Fused/Ref2VA)")
    p.add_argument("--verify-only", action="store_true", help="only validate an existing output")
    return p.parse_args()


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
        f.write("\n")


def fail(msg: str) -> None:
    raise SystemExit(f"ERROR: {msg}")


def find_index(directory: Path) -> Path | None:
    for name in INDEX_CANDIDATES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    candidates = sorted(directory.glob("*.index.json"))
    return candidates[0] if candidates else None


def check_transformer(name: str, directory: Path, need_rope: bool = False) -> dict:
    if not directory.is_dir():
        fail(f"{name} directory not found: {directory}")
    index = find_index(directory)
    config = directory / "config.json"
    if index is None:
        tried = ", ".join(INDEX_CANDIDATES)
        fail(f"{name} index missing in {directory} (tried: {tried})")
    if not config.is_file():
        fail(f"{name} config.json missing: {config}")

    weight_map = load_json(index)["weight_map"]
    missing = sorted({f for f in weight_map.values() if not (directory / f).is_file()})
    if missing:
        fail(f"{name} has {len(missing)} missing shard(s), e.g. {missing[:3]}")
    empty = sorted(
        {f for f in weight_map.values() if (directory / f).stat().st_size == 0}
    )
    if empty:
        fail(f"{name} has {len(empty)} empty shard(s), e.g. {empty[:3]}")
    if need_rope and "rope.inv_freq" not in weight_map:
        fail(f"{name} index has no rope.inv_freq")
    print(f"[ OK ] {name}: {len(weight_map)} tensors, {len(set(weight_map.values()))} shards")
    return weight_map


def preflight(source_dir: Path, base_model_dir: Path, check_reference: bool) -> tuple[Path, Path]:
    base = base_model_dir / "Ref2VA"
    if not (base / "model_index.json").is_file():
        fail(f"base model_index.json missing: {base / 'model_index.json'}")
    for comp in COMPONENTS:
        if not (base / comp).exists():
            fail(f"base component missing: {base / comp}")

    source_tf = source_dir / "transformer_ref"
    check_transformer("source transformer_ref", source_tf)

    cfg = load_json(source_tf / "config.json")
    if cfg.get("num_layers") != EXPECTED_LAYERS:
        fail(f"source num_layers={cfg.get('num_layers')}, expected {EXPECTED_LAYERS}")
    if cfg.get("num_attention_heads") != EXPECTED_HEADS:
        fail(f"source num_attention_heads={cfg.get('num_attention_heads')}, expected {EXPECTED_HEADS}")
    if cfg.get("attention_head_dim") != EXPECTED_HEAD_DIM:
        fail(f"source attention_head_dim={cfg.get('attention_head_dim')}, expected {EXPECTED_HEAD_DIM}")

    manifest_path = source_dir / "export_manifest.json"
    if not manifest_path.is_file():
        fail(f"export_manifest.json missing: {manifest_path}")
    manifest = load_json(manifest_path)
    if manifest.get("transformer_component") != "transformer_ref":
        fail(f"transformer_component={manifest.get('transformer_component')}, expected transformer_ref")
    if manifest.get("model_type") != "ref2va":
        fail(f"model_type={manifest.get('model_type')}, expected ref2va")
    if manifest.get("num_inference_steps") != EXPECTED_STEPS:
        fail(f"num_inference_steps={manifest.get('num_inference_steps')}, expected {EXPECTED_STEPS}")
    if abs(float(manifest.get("vsa_sparsity", -1)) - EXPECTED_SPARSITY) > 1e-9:
        fail(f"vsa_sparsity={manifest.get('vsa_sparsity')}, expected {EXPECTED_SPARSITY}")
    print(f"[ OK ] export_manifest: ref2va / {EXPECTED_STEPS}-step / vsa_sparsity={EXPECTED_SPARSITY}")

    reference_tf = base / "transformer"
    if check_reference:
        check_transformer("reference Ref2VA/transformer", reference_tf, need_rope=True)
    return source_tf, reference_tf


def load_converter():
    sys.path.insert(0, str(TOOLS_DIR))
    import convert_fasth3_8step_v2 as conv

    return conv


def run_conversion(conv, source_tf: Path, reference_tf: Path, tmp_tf: Path) -> None:
    conv.convert(str(source_tf), str(reference_tf), str(tmp_tf))
    if not conv.verify(str(source_tf), str(reference_tf), str(tmp_tf)):
        fail("conversion numerical verification failed")


def merge_config(source_tf: Path, output_tf: Path) -> None:
    src_cfg = load_json(source_tf / "config.json")
    out_cfg = load_json(output_tf / "config.json")

    merged = dict(src_cfg)
    for key, value in out_cfg.items():
        merged.setdefault(key, value)
    for key in ("_class_name", "_diffusers_version"):
        if key in out_cfg:
            merged[key] = out_cfg[key]
    merged["pdd_steps"] = int(src_cfg.get("pdd_steps", 32))

    if merged["pdd_steps"] != 32:
        fail(f"merged pdd_steps={merged['pdd_steps']}, expected 32")
    with open(output_tf / "config.json", "w") as f:
        json.dump(merged, f, indent=2)
        f.write("\n")
    print("[ OK ] transformer/config.json merged, pdd_steps=32")


def link_components(base: Path, output_dir: Path) -> None:
    for comp in COMPONENTS:
        dst = output_dir / comp
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            print(f"[WARN] {dst} exists as a real directory, skipped")
            continue
        os.symlink(os.path.realpath(base / comp), dst)


def copy_schedulers(source_dir: Path, output_dir: Path) -> None:
    for name in SCHEDULERS:
        src = source_dir / name
        if not src.is_dir():
            continue
        dst = output_dir / name
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"[ OK ] copied {name}/")


def write_model_index(base: Path, source_dir: Path, output_dir: Path) -> None:
    index = load_json(base / "model_index.json")
    h3 = index.setdefault("_minimax_h3", {})
    h3.update(
        {
            "partition": "ref2va",
            "tasks": ["ref2va"],
            "sigma_shift_scales": SIGMA_SHIFT_SCALES,
            "base_schedule": BASE_SCHEDULE,
            "vsa": True,
        }
    )
    write_json(output_dir / "model_index.json", index)
    link_components(base, output_dir)
    copy_schedulers(source_dir, output_dir)
    print("[ OK ] model_index.json + component symlinks")


def validate(output_dir: Path, base: Path, source_tf: Path, conv) -> None:
    errors: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("[ OK ] " if ok else "[FAIL] ") + msg)
        if not ok:
            errors.append(msg)

    index_path = output_dir / "model_index.json"
    check(index_path.is_file(), "model_index.json exists")
    index = load_json(index_path) if index_path.is_file() else {}
    h3 = index.get("_minimax_h3", {})
    check(h3.get("partition") == "ref2va", f"partition={h3.get('partition')}")
    check(h3.get("tasks") == ["ref2va"], f"tasks={h3.get('tasks')}")
    check(
        h3.get("sigma_shift_scales") == SIGMA_SHIFT_SCALES,
        f"sigma_shift_scales={h3.get('sigma_shift_scales')}",
    )
    check(h3.get("base_schedule") == BASE_SCHEDULE, f"base_schedule={h3.get('base_schedule')}")
    check(h3.get("vsa") is True, f"vsa={h3.get('vsa')}")

    tf = output_dir / "transformer"
    out_index_path = tf / OUTPUT_INDEX_NAME
    check(out_index_path.is_file(), f"transformer/{OUTPUT_INDEX_NAME} exists")
    weight_map = load_json(out_index_path)["weight_map"] if out_index_path.is_file() else {}

    source_index = find_index(source_tf)
    if source_index is None:
        fail(f"source index missing in {source_tf}")
    src_wm = load_json(source_index)["weight_map"]
    expected: set[str] = set()
    unmapped = []
    for key in src_wm:
        target, kind, _extra = conv.map_key(key)
        if kind == "unmapped":
            unmapped.append(key)
        else:
            expected.add(target)
    expected.add("rope.inv_freq")
    actual = set(weight_map)
    check(not unmapped, f"all source keys mapped (unmapped={len(unmapped)})")
    check(
        actual == expected,
        f"output key set (missing={len(expected - actual)}, extra={len(actual - expected)})",
    )
    check("rope.inv_freq" in weight_map, "transformer index contains rope.inv_freq")

    gates = [key for key in weight_map if key.endswith("attn.to_gate_compress.weight")]
    check(len(gates) == EXPECTED_GATES, f"VSA compression gates={len(gates)} (expect {EXPECTED_GATES})")
    check(
        bool(gates) and all(weight_map[key] == GATES_NAME for key in gates),
        "all gates stored in model-gates.safetensors",
    )
    check((tf / GATES_NAME).is_file(), f"{GATES_NAME} exists")

    missing = sorted({f for f in weight_map.values() if not (tf / f).is_file()})
    check(not missing, f"transformer shards complete (missing={missing[:3]})")

    cfg = load_json(tf / "config.json") if (tf / "config.json").is_file() else {}
    check(cfg.get("pdd_steps") == 32, f"transformer config pdd_steps={cfg.get('pdd_steps')}")
    check(cfg.get("num_layers") == EXPECTED_LAYERS, f"num_layers={cfg.get('num_layers')}")
    check(cfg.get("num_attention_heads") == EXPECTED_HEADS, f"num_attention_heads={cfg.get('num_attention_heads')}")
    check(cfg.get("attention_head_dim") == EXPECTED_HEAD_DIM, f"attention_head_dim={cfg.get('attention_head_dim')}")

    for comp in COMPONENTS:
        check((output_dir / comp).exists(), f"{comp}/ present")

    print(f"\ntransformer: {len(weight_map)} tensors, {len(set(weight_map.values()))} shards")
    if errors:
        fail(f"{len(errors)} validation check(s) failed")


def main() -> None:
    args = parse_args()
    models = Path(args.models)
    source_dir = Path(args.source) if args.source else models / "FastVideo-FastH3-Omni-8-Step-V1"
    base_model_dir = Path(args.base_model) if args.base_model else models / "MiniMax-H3"
    output_dir = Path(args.output) if args.output else models / "FastH3-Omni-8-Step-Fused" / "Ref2VA"

    print(f"source     : {source_dir}")
    print(f"base model : {base_model_dir}")
    print(f"output     : {output_dir}")

    source_tf, reference_tf = preflight(source_dir, base_model_dir, check_reference=not args.verify_only)
    conv = load_converter()
    base = base_model_dir / "Ref2VA"

    if args.verify_only:
        validate(output_dir, base, source_tf, conv)
        print("[PASS] 7.5.1 Omni checkpoint ready:", output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_tf = output_dir / f".transformer.tmp-{os.getpid()}"
    if tmp_tf.exists():
        shutil.rmtree(tmp_tf)

    try:
        run_conversion(conv, source_tf, reference_tf, tmp_tf)
        merge_config(source_tf, tmp_tf)

        final_tf = output_dir / "transformer"
        if final_tf.is_symlink() or final_tf.is_file():
            final_tf.unlink()
        elif final_tf.is_dir():
            shutil.rmtree(final_tf)
        os.replace(tmp_tf, final_tf)
    finally:
        if tmp_tf.exists():
            shutil.rmtree(tmp_tf, ignore_errors=True)

    write_model_index(base, source_dir, output_dir)
    validate(output_dir, base, source_tf, conv)
    print("[PASS] 7.5.1 Omni checkpoint ready:", output_dir)


if __name__ == "__main__":
    main()
