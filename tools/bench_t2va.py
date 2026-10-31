#!/usr/bin/env python3
"""T2VA stage-duration harness: warmup, then measure 5/10/15s @768p 16:9.

Records only post-warmup runs. Usage:
    bench_t2va.py <tag> [port] [steps] [prompt_file]
Writes /tmp/bench_<tag>.json and (for the 10s run) an mp4 under OUTPUT_DIR.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

TAG = sys.argv[1]
PORT = sys.argv[2] if len(sys.argv) > 2 else "9098"
STEPS = sys.argv[3] if len(sys.argv) > 3 else "4"
PROMPT_FILE = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "t2va_official_prompt.txt")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(os.getcwd(), "outputs"))
BASE = f"http://127.0.0.1:{PORT}"
MODEL = None


def post_video(seconds):
    cmd = [
        "curl", "-s", "-m", "1800", "-X", "POST", f"{BASE}/v1/videos",
        "-F", f"model={MODEL}", "-F", f"prompt=<{PROMPT_FILE}",
        "-F", f"num_inference_steps={STEPS}", "-F", "aspect_ratio=16:9",
        "-F", "resolution=768p", "-F", f"seconds={seconds}", "-F", "seed=0",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def wait(vid, timeout=2400):
    t0 = time.time()
    while time.time() - t0 < timeout:
        with urllib.request.urlopen(f"{BASE}/v1/videos/{vid}", timeout=30) as r:
            d = json.load(r)
        if d.get("status") in ("completed", "failed"):
            return d
        time.sleep(5)
    return {"status": "timeout"}


def main():
    global MODEL
    with urllib.request.urlopen(f"{BASE}/v1/models", timeout=30) as r:
        MODEL = json.load(r)["data"][0]["id"]
    print(f"[{TAG}] model={MODEL}", flush=True)

    print(f"[{TAG}] warmup 5s ...", flush=True)
    r = wait(post_video(5)["id"])
    print(f"[{TAG}] warmup status={r.get('status')} t={r.get('inference_time_s')}", flush=True)

    out = {"tag": TAG, "model": MODEL, "warmup_s": r.get("inference_time_s"), "runs": {}}
    for sec in (5, 10, 15):
        print(f"[{TAG}] measure {sec}s ...", flush=True)
        d = post_video(sec)
        r = wait(d["id"])
        if sec == 10 and r.get("status") == "completed":
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            dst = os.path.join(OUTPUT_DIR, f"{TAG}_10s_official.mp4")
            subprocess.run(["curl", "-s", "-m", "600", "-o", dst,
                            f"{BASE}/v1/videos/{d['id']}/content"], check=False)
            print(f"[{TAG}] saved video -> {dst}", flush=True)
        sd = r.get("stage_durations") or {}
        out["runs"][str(sec)] = {
            "status": r.get("status"),
            "inference_time_s": r.get("inference_time_s"),
            "encode": sd.get("MiniMaxH3Pipeline.encode_prompt"),
            "diffuse": sd.get("MiniMaxH3Pipeline.diffuse"),
            "decode": sd.get("MiniMaxH3Pipeline.decode"),
        }
        print(f"[{TAG}] {sec}s -> {json.dumps(out['runs'][str(sec)], ensure_ascii=False)}", flush=True)

    with open(f"/tmp/bench_{TAG}.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[{TAG}] DONE -> /tmp/bench_{TAG}.json", flush=True)


if __name__ == "__main__":
    main()
