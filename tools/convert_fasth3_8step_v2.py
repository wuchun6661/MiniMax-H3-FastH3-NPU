#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Convert a native FastVideo FastH3 full checkpoint into the vLLM-Omni H3
native transformer layout used by the NPU FL2VA deployment.

Unlike the 4-step Dense/VSA variants (base H3 + adapter, fused by
``prepare_fasth3_dense.py`` / ``prepare_fasth3_vsa.py``), the 8-Step-V2 release
is a **full checkpoint** in the FastVideo/diffusersnamespace. It needs a
naming/layout conversion only — weights are byte-identical, no arithmetic.

Mapping is the tensor-verified table from
``vllm_omni/diffusion/models/minimax_h3/fasth3.py`` (``_MODEL_LEVEL_TARGETS``,
``_BLOCK_TARGETS``, ``_BLOCK_PREFIXES``) applied to full-rank weights:
  * ``transformer_blocks.N.`` -> ``blocks.N.`` (and ``token_refiner.refiner_blocks.`` -> ``token_refiner.blocks.``)
  * split ``attn.to_q/to_k/to_v`` -> head-interleaved ``attn.qkv_proj``
  * value-first ``ff.net.0.proj`` -> gate-first ``mlp.fc1``
  * compression gates split into a separate ``model-gates.safetensors``

Usage:
    python3 convert_fasth3_8step_v2.py \
        --source /path/to/FastVideo-FastH3-8-Step-V2/transformer \
        --reference /path/to/MiniMax-H3/FL2VA/transformer \
        --output /path/to/FastH3-8-StepV2-Fused/FL2VA/transformer

    # Verify an existing conversion:
    python3 convert_fasth3_8step_v2.py --verify \
        --source ... --reference ... --output ...

``--reference`` is the native H3 FL2VA transformer, used only for the
``rope.inv_freq`` buffer and the ``config.json`` that FastVideo does not store
in its native layout.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

NUM_HEADS = 56
HEAD_DIM = 128
SHARD_MAX = 5 * 1024**3

MODEL_LEVEL = {
    "proj_in": "video_patch_proj",
    "proj_out": "final_layer.video_out",
    "audio_proj_in": "audio_patch_proj",
    "audio_proj_out": "final_layer.audio_out",
    "context_embedder": "condition_proj",
    "time_embedder.linear_1": "time_embedder.proj_in",
    "time_embedder.linear_2": "time_embedder.proj_out",
    "norm_out.linear": "final_layer.adaln_proj.linear",
    "norm_out.norm": "final_layer.norm",
}
IDENTITY = {"token_refiner.final_norm"}
PREFIXES = (
    ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
    ("transformer_blocks.", "blocks."),
)
QKV = {"attn.to_q": "q", "attn.to_k": "k", "attn.to_v": "v"}
BLOCK = {
    "attn.to_out.0": "attn.out_proj",
    "attn.to_gate_compress": "attn.to_gate_compress",
    "ff.net.0.proj": "mlp.fc1",
    "ff.net.2": "mlp.fc2",
    "adaln_proj.linear": "adaln_proj.linear",
    "norm1": "norm1",
    "norm2": "norm2",
    "attn.norm_q": "attn.q_norm",
    "attn.norm_k": "attn.k_norm",
}
ALL_SUFFIX = sorted(list(QKV) + list(BLOCK), key=len, reverse=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert FastVideo FastH3 8-Step-V2 -> vLLM-Omni native H3 transformer layout",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--source", required=True, help="FastVideo native transformer dir (source)")
    p.add_argument("--reference", required=True, help="native MiniMax-H3 FL2VA transformer dir (rope.inv_freq + config.json)")
    p.add_argument("--output", required=True, help="output transformer dir")
    p.add_argument("--verify", action="store_true", help="verify an existing output instead of converting")
    return p.parse_args()


def split_param(k: str) -> tuple[str, str]:
    for suf in (".weight", ".bias", ".inv_freq"):
        if k.endswith(suf):
            return k[: -len(suf)], suf
    return k, ""


def map_key(k: str):
    """Return (target_key, kind, extra). kind in copy/qkv/fc1/gate/unmapped."""
    stem, p = split_param(k)
    if stem in IDENTITY:
        return stem + p, "copy", stem
    if stem in MODEL_LEVEL:
        return MODEL_LEVEL[stem] + p, "copy", stem
    pref = None
    for sp, dp in PREFIXES:
        if stem.startswith(sp):
            pref, rest = sp, stem[len(sp):]
            break
    if pref is None:
        return None, "unmapped", None
    dp = dict(PREFIXES)[pref]
    m = re.match(r"^(\d+)\.(.+)$", rest)
    if not m:
        return None, "unmapped", None
    idx, sub = m.group(1), m.group(2)
    hit = next((s for s in ALL_SUFFIX if sub == s or sub.startswith(s + ".")), None)
    if hit is None:
        return None, "unmapped", None
    tail = sub[len(hit):]
    if hit in QKV:
        return f"{dp}{idx}.attn.qkv_proj{p}", "qkv", (f"{dp}{idx}.attn", QKV[hit])
    if hit in ("ff.net.0.proj", "ff.net.2"):
        tgt = f"{dp}{idx}.{BLOCK[hit]}{tail}{p}"
        kind = "fc1" if hit == "ff.net.0.proj" else "copy"
        return tgt, kind, f"{dp}{idx}.{hit}{tail}{p}"
    tgt = f"{dp}{idx}.{BLOCK[hit]}{tail}{p}"
    kind = "gate" if hit == "attn.to_gate_compress" else "copy"
    return tgt, kind, f"{dp}{idx}.{hit}{tail}{p}"


def convert(src: str, ref: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    src_index = json.load(open(os.path.join(src, "diffusion_pytorch_model.safetensors.index.json")))
    src_wm = src_index["weight_map"]
    src_keys = list(src_wm.keys())

    handles: dict[str, safe_open] = {}

    def get_src(key):
        fn = src_wm[key]
        h = handles.get(fn)
        if h is None:
            h = safe_open(os.path.join(src, fn), "pt")
            handles[fn] = h
        return h.get_tensor(key)

    plan: dict[str, dict] = {}
    unmapped: list[str] = []
    for k in src_keys:
        tgt, kind, extra = map_key(k)
        if kind == "unmapped":
            unmapped.append(k)
            continue
        slot = plan.setdefault(tgt, {"kind": kind, "parts": {}, "srcs": []})
        if kind == "qkv":
            _base, qkv_slot = extra
            plan[tgt]["parts"][qkv_slot] = k
        else:
            plan[tgt]["parts"]["whole"] = k
        plan[tgt]["srcs"].append(k)
    if unmapped:
        print(f"ERROR: {len(unmapped)} unmapped source keys", file=sys.stderr)
        for u in unmapped[:20]:
            print("  ", u, file=sys.stderr)
        sys.exit(2)

    # rope.inv_freq + config.json come from native H3 (FastVideo does not store them).
    ref_files = [f for f in os.listdir(ref) if f.endswith(".safetensors") and "index" not in f]
    ref_wm = json.load(open(os.path.join(ref, next(f for f in os.listdir(ref) if f.endswith(".index.json")))))["weight_map"]
    rope_fn = ref_wm["rope.inv_freq"]
    rope = safe_open(os.path.join(ref, rope_fn), "pt").get_tensor("rope.inv_freq").contiguous()
    plan["rope.inv_freq"] = {"kind": "copy", "parts": {"whole": None}, "srcs": [], "_tensor": rope}

    file_order = {fn: i for i, fn in enumerate(sorted(set(src_wm.values())))}

    def sort_key(k):
        if k == "rope.inv_freq":
            return (10**6, k)
        return (min(file_order[src_wm[s]] for s in plan[k]["srcs"]), k)

    targets = sorted(plan.keys(), key=sort_key)
    print(f"source keys: {len(src_keys)}  targets: {len(targets)}")
    non_gate = [t for t in targets if plan[t]["kind"] != "gate"]
    gates = [t for t in targets if plan[t]["kind"] == "gate"]

    def build(t):
        spec = plan[t]
        kind = spec["kind"]
        if "_tensor" in spec:
            return spec["_tensor"]
        if kind == "qkv":
            parts = spec["parts"]
            if set(parts) != {"q", "k", "v"}:
                raise RuntimeError(f"{t}: incomplete qkv {set(parts)}")
            tensors = []
            for s in ("q", "k", "v"):
                w = get_src(parts[s])
                if w.shape[0] != NUM_HEADS * HEAD_DIM:
                    raise RuntimeError(f"{parts[s]} unexpected rows {tuple(w.shape)}")
                tensors.append(w.reshape(NUM_HEADS, HEAD_DIM, *w.shape[1:]))
            return torch.cat(tensors, dim=1).reshape(NUM_HEADS * 3 * HEAD_DIM, *w.shape[1:]).contiguous()
        w = get_src(spec["parts"]["whole"])
        if kind == "fc1":
            if w.shape[0] % 2:
                raise RuntimeError(f"{t}: fc1 rows not even {tuple(w.shape)}")
            a, b = w.chunk(2, dim=0)
            return torch.cat([b, a], dim=0).contiguous()
        return w.contiguous()

    shard_paths: list[str] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_keys: list[list[str]] = []

    def flush():
        nonlocal cur, cur_bytes
        if not cur:
            return
        idx = len(shard_paths) + 1
        tmp = os.path.join(dst, f".tmp-shard-{idx:05d}.safetensors")
        save_file(cur, tmp, metadata={"format": "pt"})
        shard_paths.append(tmp)
        shard_keys.append(list(cur.keys()))
        print(f"  wrote shard {idx} ({cur_bytes / 1e9:.2f} GB, {len(cur)} tensors)", flush=True)
        cur = {}
        cur_bytes = 0

    t0 = time.time()
    for t in non_gate:
        tensor = build(t)
        cur[t] = tensor
        cur_bytes += tensor.numel() * tensor.element_size()
        if cur_bytes >= SHARD_MAX:
            flush()
    flush()

    total = len(shard_paths)
    weight_map = {}
    for idx, tmp in enumerate(shard_paths, start=1):
        final = os.path.join(dst, f"model-{idx:05d}-of-{total:05d}.safetensors")
        if os.path.exists(final):
            os.remove(final)
        os.rename(tmp, final)
        for k in shard_keys[idx - 1]:
            weight_map[k] = os.path.basename(final)

    if gates:
        gate_tensors = {t: build(t) for t in gates}
        gpath = os.path.join(dst, "model-gates.safetensors")
        save_file(gate_tensors, gpath, metadata={"format": "pt"})
        for k in gate_tensors:
            weight_map[k] = "model-gates.safetensors"
        print(f"  wrote model-gates.safetensors ({len(gates)} tensors)", flush=True)

    index = {
        "metadata": {
            "total_size": sum(os.path.getsize(os.path.join(dst, f)) for f in set(weight_map.values()))
        },
        "weight_map": weight_map,
    }
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
    shutil.copyfile(os.path.join(ref, "config.json"), os.path.join(dst, "config.json"))
    print(f"DONE in {time.time() - t0:.1f}s  shards={total}  ordinary={len(non_gate)}  gates={len(gates)}")


def reorder(weight, num_query_groups=NUM_HEADS, head_dim=HEAD_DIM):
    per_group = 3 * head_dim
    rest = weight.shape[1:]
    g = weight.reshape(num_query_groups, per_group, *rest)
    q, k, v = torch.split(g, [head_dim, head_dim, head_dim], dim=1)
    return torch.cat(
        [
            q.reshape(num_query_groups * head_dim, *rest),
            k.reshape(num_query_groups * head_dim, *rest),
            v.reshape(num_query_groups * head_dim, *rest),
        ],
        dim=0,
    )


def verify(src: str, ref: str, out: str) -> bool:
    swm = json.load(open(os.path.join(src, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    owm = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
    sh: dict[str, safe_open] = {}
    oh: dict[str, safe_open] = {}

    def S(k):
        if swm[k] not in sh:
            sh[swm[k]] = safe_open(os.path.join(src, swm[k]), "pt")
        return sh[swm[k]].get_tensor(k)

    def O(k):
        if owm[k] not in oh:
            oh[owm[k]] = safe_open(os.path.join(out, owm[k]), "pt")
        return oh[owm[k]].get_tensor(k)

    ok = True
    for b in (0, 14, 49):
        src_qkv = torch.cat(
            [S(f"transformer_blocks.{b}.attn.to_q.weight"), S(f"transformer_blocks.{b}.attn.to_k.weight"), S(f"transformer_blocks.{b}.attn.to_v.weight")],
            0,
        )
        got = reorder(O(f"blocks.{b}.attn.qkv_proj.weight"))
        eq = torch.equal(src_qkv, got)
        ok &= eq
        print(f"block {b} qkv reorder equal: {eq}  maxdiff {(src_qkv.float() - got.float()).abs().max().item()}")
        a, c = O(f"blocks.{b}.mlp.fc1.weight").chunk(2, 0)
        eq = torch.equal(torch.cat([c, a], 0), S(f"transformer_blocks.{b}.ff.net.0.proj.weight"))
        ok &= eq
        print(f"block {b} fc1 swap equal: {eq}")
        eq = torch.equal(O(f"blocks.{b}.attn.to_gate_compress.weight"), S(f"transformer_blocks.{b}.attn.to_gate_compress.weight"))
        ok &= eq
        print(f"block {b} gate equal: {eq}")

    r = 0
    src_qkv = torch.cat(
        [
            S(f"token_refiner.refiner_blocks.{r}.attn.to_q.weight"),
            S(f"token_refiner.refiner_blocks.{r}.attn.to_k.weight"),
            S(f"token_refiner.refiner_blocks.{r}.attn.to_v.weight"),
        ],
        0,
    )
    eq = torch.equal(src_qkv, reorder(O(f"token_refiner.blocks.{r}.attn.qkv_proj.weight")))
    ok &= eq
    print(f"refiner qkv equal: {eq}")
    for sk, tk in [
        ("proj_in.weight", "video_patch_proj.weight"),
        ("context_embedder.weight", "condition_proj.weight"),
        ("time_embedder.linear_1.weight", "time_embedder.proj_in.weight"),
        ("norm_out.linear.weight", "final_layer.adaln_proj.linear.weight"),
    ]:
        eq = torch.equal(S(sk), O(tk))
        ok &= eq
        print(f"{sk} -> {tk}: {eq}")
    print("q_norm equal:", torch.equal(S("transformer_blocks.0.attn.norm_q.weight"), O("blocks.0.attn.q_norm.weight")))
    print("\n[PASS]" if ok else "\n[FAIL]")
    return ok


def main():
    args = parse_args()
    if args.verify:
        sys.exit(0 if verify(args.source, args.reference, args.output) else 1)
    convert(args.source, args.reference, args.output)


if __name__ == "__main__":
    main()
