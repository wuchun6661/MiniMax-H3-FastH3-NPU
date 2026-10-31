#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""
Prepare a FastH3 VSA 4-step fused checkpoint for DLO deployment on Ascend NPU.

Same rationale as prepare_fasth3_dense.py: Ascend A3 (65 GB HBM) needs
Distributed Layerwise Offload (DLO), which mmap-loads pre-sharded safetensors
and bypasses load_weights() — so the adapter must be fused offline.

A VSA adapter differs from the Dense one in one structural way: besides the
rank-64 factors and full-rank deltas it carries 50 ``.set_weight`` tensors for
``to_gate_compress`` compression gates that do not exist in the base
transformer. The fusion injects them into the weight stream at load time; here
they are written into an extra safetensors shard and registered in the shard
index so DLO's host-weight plan binds them like any other tensor.

The output model_index.json additionally marks the release ``vsa: true`` so the
pipeline creates the gate modules for this pre-fused checkpoint (no
--lora-path) and serves it with the FASTVIDEO_VSA attention backend.

Usage:
    python3 prepare_fasth3_vsa.py \
        --base-model /path/to/MiniMax-H3/FL2VA \
        --adapter /path/to/vsa-datafree/adapter_model.safetensors \
        --output /path/to/FastH3-VSA-Fused/FL2VA

    # Verify the output:
    python3 prepare_fasth3_vsa.py \
        --output /path/to/FastH3-VSA-Fused/FL2VA \
        --verify-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Model architecture constants (MiniMax-H3)
# ---------------------------------------------------------------------------
HEAD_DIM = 128
NUM_BLOCKS = 50
NUM_REFINER_BLOCKS = 2

# FastH3 four-step sigma positions (the distillation contract). The pipeline
# applies its per-modality shifts (video=12, audio=3) on top.
FASTH3_BASE_SCHEDULE = [0.999, 0.749, 0.5, 0.25, 0.0]

# The extra shard that carries the VSA compression gates.
GATES_SHARD = "model-gates.safetensors"

# Components to symlink from base model (everything except transformer)
SYMLINK_COMPONENTS = [
    "audio_vae",
    "video_vae",
    "text_encoder",
    "tokenizer",
    "processor",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare FastH3 VSA 4-step fused checkpoint for DLO on Ascend NPU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Path to base MiniMax-H3 FL2VA directory (contains transformer/, text_encoder/, etc.)",
    )
    p.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Path to FastH3 VSA adapter file (adapter_model.safetensors)",
    )
    p.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for the fused FL2VA checkpoint",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing output directory (skip fusion)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output transformer directory",
    )
    return p.parse_args()


def find_vllm_omni() -> bool:
    """Try to import vllm_omni; add common paths if not found."""
    try:
        import vllm_omni  # noqa: F401
        return True
    except ImportError:
        for candidate in ["/vllm-workspace/vllm-omni", "/vllm-workspace/vllm"]:
            if os.path.isdir(candidate) and candidate not in sys.path:
                sys.path.insert(0, candidate)
        try:
            import vllm_omni  # noqa: F401
            return True
        except ImportError:
            return False


def fuse_transformer(base_transformer: str, adapter_path: str, output_transformer: str) -> int:
    """Fuse FastH3 VSA adapter into base transformer weights, shard by shard.

    Returns the number of gate tensors written into the extra shard.
    """
    import torch
    from safetensors.torch import load_file, save_file
    from vllm_omni.diffusion.models.minimax_h3.fasth3 import FastH3WeightFusion

    os.makedirs(output_transformer, exist_ok=True)

    print(f"[1/4] Loading FastH3 VSA adapter from {adapter_path}")
    t0 = time.time()
    fusion = FastH3WeightFusion.from_path(
        adapter_path,
        head_dim=HEAD_DIM,
        num_blocks=NUM_BLOCKS,
        num_refiner_blocks=NUM_REFINER_BLOCKS,
    )
    if fusion is None:
        print("ERROR: file not recognized as a FastH3 adapter.")
        print("       Check that the safetensors metadata contains the FastH3 identity marker.")
        sys.exit(1)
    if not fusion.requires_vsa:
        print("ERROR: this adapter carries no VSA compression gates (requires_vsa=False).")
        print("       Use prepare_fasth3_dense.py for the Dense variant.")
        sys.exit(1)
    print(f"       Adapter loaded in {time.time() - t0:.1f}s  (VSA gates: yes)")

    # Discover shards
    shard_files = sorted(
        f for f in os.listdir(base_transformer)
        if f.endswith(".safetensors") and "index" not in f
    )
    if not shard_files:
        print(f"ERROR: no .safetensors shards found in {base_transformer}")
        sys.exit(1)
    print(f"       Found {len(shard_files)} transformer shards")

    # Fuse each shard
    print(f"\n[2/4] Fusing transformer shards -> {output_transformer}")
    total_fused = 0
    total_tensors = 0
    t_total = time.time()

    for i, shard_file in enumerate(shard_files, 1):
        shard_path = os.path.join(base_transformer, shard_file)
        out_path = os.path.join(output_transformer, shard_file)

        t1 = time.time()
        shard_data = load_file(shard_path, device="cpu")
        fused_data = {}
        fused_count = 0

        for key, tensor in shard_data.items():
            fused_tensor = fusion.fuse(key, tensor)
            if fused_tensor is not tensor:
                fused_count += 1
                fused_data[key] = fused_tensor.to("cpu").to(torch.bfloat16)
            else:
                fused_data[key] = tensor

        save_file(fused_data, out_path)
        total_fused += fused_count
        total_tensors += len(shard_data)
        elapsed = time.time() - t1
        print(f"       [{i}/{len(shard_files)}] {shard_file}: "
              f"{len(shard_data)} tensors, {fused_count} fused ({elapsed:.1f}s)")
        del shard_data, fused_data

    # The compression gates have no counterpart in the base checkpoint: write
    # them into an extra shard and register them in the shard index.
    gates = dict(fusion._injections)
    if not gates:
        print("ERROR: adapter declares VSA but produced no gate tensors")
        sys.exit(1)
    print(f"\n[3/4] Writing {len(gates)} compression gates -> {GATES_SHARD}")
    gate_data = {name: tensor.to("cpu").to(torch.bfloat16) for name, tensor in gates.items()}
    save_file(gate_data, os.path.join(output_transformer, GATES_SHARD))

    index_files = [f for f in os.listdir(base_transformer) if f.endswith(".index.json")]
    if not index_files:
        print("ERROR: no shard index json found in base transformer")
        sys.exit(1)
    index_name = index_files[0]
    with open(os.path.join(base_transformer, index_name)) as f:
        index = json.load(f)
    for name in gate_data:
        index["weight_map"][name] = GATES_SHARD
    index["metadata"]["total_size"] = int(index["metadata"].get("total_size", 0)) + sum(
        t.numel() * t.element_size() for t in gate_data.values()
    )
    with open(os.path.join(output_transformer, index_name), "w") as f:
        json.dump(index, f, indent=2)
    print(f"       Registered in {index_name} (weight_map now {len(index['weight_map'])} keys)")

    # Close the fusion: every adapter edit must have met a checkpoint tensor,
    # and every gate must be accounted for.
    fusion.validate_fully_applied(loaded=set(fusion._patches) | set(gates))
    print(f"\n       Fusion complete: {total_fused}/{total_tensors} tensors modified "
          f"({time.time() - t_total:.1f}s total)")

    # Copy metadata files (config.json, etc.)
    for fname in os.listdir(base_transformer):
        if fname.endswith(".json") and fname != index_name:
            src = os.path.join(base_transformer, fname)
            dst = os.path.join(output_transformer, fname)
            shutil.copy2(src, dst)
            print(f"       Copied {fname}")

    return len(gates)


def assemble_fl2va_directory(base_model: str, output_dir: str) -> None:
    """Create symlinks for non-transformer components."""
    print(f"\nAssembling FL2VA directory structure")
    os.makedirs(output_dir, exist_ok=True)

    for component in SYMLINK_COMPONENTS:
        src = os.path.join(base_model, component)
        dst = os.path.join(output_dir, component)
        if not os.path.exists(src):
            print(f"       WARNING: {component}/ not found in base model, skipping")
            continue
        if os.path.exists(dst):
            if os.path.islink(dst):
                current_target = os.readlink(dst)
                real_src = os.path.realpath(src)
                if os.path.realpath(current_target) == real_src:
                    print(f"       {component}/ -> symlink already correct")
                    continue
                os.unlink(dst)
            else:
                print(f"       {component}/ exists and is not a symlink, skipping")
                continue
        os.symlink(os.path.realpath(src), dst)
        print(f"       {component}/ -> {os.path.realpath(src)}")


def write_model_index(base_model: str, output_dir: str) -> None:
    """Write model_index.json with base_schedule and the VSA marker."""
    print(f"\nWriting model_index.json with base_schedule + vsa marker")
    src_index = os.path.join(base_model, "model_index.json")
    if not os.path.exists(src_index):
        print(f"ERROR: {src_index} not found")
        sys.exit(1)

    with open(src_index) as f:
        index = json.load(f)

    h3_meta = index.get("_minimax_h3", {})
    h3_meta["base_schedule"] = FASTH3_BASE_SCHEDULE
    h3_meta["vsa"] = True
    index["_minimax_h3"] = h3_meta

    dst_index = os.path.join(output_dir, "model_index.json")
    with open(dst_index, "w") as f:
        json.dump(index, f, indent=4)
        f.write("\n")

    print(f"       base_schedule: {FASTH3_BASE_SCHEDULE}")
    print(f"       vsa: true")
    print(f"       Written to {dst_index}")


def verify_output(output_dir: str) -> bool:
    """Verify the fused checkpoint directory is complete and correct."""
    print("\n" + "=" * 60)
    print("Verification")
    print("=" * 60)
    ok = True

    transformer_dir = os.path.join(output_dir, "transformer")
    if not os.path.isdir(transformer_dir):
        print("[FAIL] transformer/ directory not found")
        return False
    shards = [f for f in os.listdir(transformer_dir) if f.endswith(".safetensors") and "index" not in f]
    if not shards:
        print("[FAIL] No .safetensors shards in transformer/")
        return False
    if GATES_SHARD not in shards:
        print(f"[FAIL] {GATES_SHARD} missing (VSA gates)")
        ok = False
    else:
        print(f"[ OK ] transformer/ has {len(shards)} shards (incl. {GATES_SHARD})")

    # Gate count check
    index_file = os.path.join(transformer_dir, "model.safetensors.index.json")
    if os.path.isfile(index_file):
        with open(index_file) as f:
            idx = json.load(f)
        gate_keys = [k for k in idx.get("weight_map", {}) if "to_gate_compress" in k]
        if len(gate_keys) == NUM_BLOCKS:
            print(f"[ OK ] {NUM_BLOCKS} to_gate_compress weights registered in index")
        else:
            print(f"[FAIL] index registers {len(gate_keys)} to_gate_compress weights, expected {NUM_BLOCKS}")
            ok = False
        # every gate key must resolve to a shard that actually carries it
        for key in gate_keys:
            shard = idx["weight_map"][key]
            if not os.path.isfile(os.path.join(transformer_dir, shard)):
                print(f"[FAIL] {key} points at missing shard {shard}")
                ok = False
    else:
        print("[FAIL] model.safetensors.index.json not found")
        ok = False

    # Key format (native, not diffusers)
    if os.path.isfile(index_file):
        with open(index_file) as f:
            idx = json.load(f)
        sample_keys = [k for k in idx.get("weight_map", {}) if "to_gate_compress" not in k][:5]
        has_native = any("blocks." in k for k in sample_keys)
        has_diffusers = any("transformer_blocks." in k for k in sample_keys)
        if has_native and not has_diffusers:
            print("[ OK ] Key format: native (blocks.N.attn.qkv_proj)")
        elif has_diffusers:
            print("[FAIL] Key format: diffusers (transformer_blocks.N.attn.to_q)")
            ok = False

    # model_index.json
    model_index = os.path.join(output_dir, "model_index.json")
    if not os.path.exists(model_index):
        print("[FAIL] model_index.json not found")
        ok = False
    else:
        with open(model_index) as f:
            idx = json.load(f)
        h3_meta = idx.get("_minimax_h3", {})
        schedule = h3_meta.get("base_schedule")
        if schedule == FASTH3_BASE_SCHEDULE:
            print(f"[ OK ] base_schedule: {schedule}")
        else:
            print(f"[FAIL] base_schedule: {schedule} (expected {FASTH3_BASE_SCHEDULE})")
            ok = False
        if h3_meta.get("vsa") is True:
            print("[ OK ] vsa marker: true")
        else:
            print("[FAIL] vsa marker missing; the pipeline will not build the gate modules")
            ok = False

    for component in SYMLINK_COMPONENTS:
        path = os.path.join(output_dir, component)
        if os.path.exists(path):
            print(f"[ OK ] {component}/")
        else:
            print(f"[FAIL] {component}/ not found")
            ok = False

    transformer_size = sum(os.path.getsize(os.path.join(transformer_dir, f)) for f in shards)
    print(f"\n       Transformer size: {transformer_size / 1e9:.1f} GB ({len(shards)} shards)")

    if ok:
        print("\n[PASS] Checkpoint is ready for DLO deployment with FASTVIDEO_VSA")
    else:
        print("\n[FAIL] Issues found, see above")
    return ok


def main():
    args = parse_args()

    if args.verify_only:
        success = verify_output(args.output)
        sys.exit(0 if success else 1)

    if not args.base_model:
        print("ERROR: --base-model is required (unless --verify-only)")
        sys.exit(1)
    if not args.adapter:
        print("ERROR: --adapter is required (unless --verify-only)")
        sys.exit(1)

    base_model = os.path.realpath(args.base_model)
    adapter_path = os.path.realpath(args.adapter)
    output_dir = os.path.realpath(args.output)

    base_transformer = os.path.join(base_model, "transformer")
    if not os.path.isdir(base_transformer):
        print(f"ERROR: transformer/ not found in {base_model}")
        print("       Make sure --base-model points to the FL2VA directory")
        sys.exit(1)

    if not os.path.isfile(adapter_path):
        print(f"ERROR: adapter file not found: {adapter_path}")
        sys.exit(1)

    output_transformer = os.path.join(output_dir, "transformer")
    if os.path.isdir(output_transformer) and os.listdir(output_transformer):
        if not args.force:
            print(f"ERROR: {output_transformer} already exists and is not empty")
            print("       Use --force to overwrite")
            sys.exit(1)
        print(f"WARNING: overwriting {output_transformer}")
        shutil.rmtree(output_transformer)

    if not find_vllm_omni():
        print("ERROR: cannot import vllm_omni")
        print("       Make sure vllm-omni is installed or in PYTHONPATH")
        sys.exit(1)

    print("=" * 60)
    print("FastH3 VSA 4-step Checkpoint Preparation")
    print("=" * 60)
    print(f"  Base model:  {base_model}")
    print(f"  Adapter:     {adapter_path}")
    print(f"  Output:      {output_dir}")
    print()

    fuse_transformer(base_transformer, adapter_path, output_transformer)
    assemble_fl2va_directory(base_model, output_dir)
    write_model_index(base_model, output_dir)
    verify_output(output_dir)


if __name__ == "__main__":
    main()
