#!/usr/bin/env python3
"""Build 200 aligned 1600x900 WebP scroll frames for vierracapital.com from the 8 stage keyframes."""
import base64, io, math, os, sys
import numpy as np
from PIL import Image

STAGES = [
    ("stage_00a_raw_parcel", (0.02, -0.34)),
    ("stage_00b_site_plan", (0.05, -0.01)),
    ("stage_00c_grading_utilities", (0.31, 0.39)),
    ("stage_01_site", (0.0, 0.0)),
    ("stage_02_structure", (-0.44, -0.19)),
    ("stage_03_facade", (0.0, 0.0)),
    ("stage_04_digital_twin", (2.16, -1.69)),
    ("stage_05_stabilized", (1.22, 3.16)),
]

W, H = 1600, 900
TOTAL_FRAMES = 200

def load_keyframe(src_dir, name, shift):
    b64_path = os.path.join(src_dir, f"{name}.webp.b64")
    webp_path = os.path.join(src_dir, f"{name}.webp")
    if os.path.exists(b64_path):
        with open(b64_path, "r") as f:
            raw = base64.b64decode(f.read())
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        im = Image.open(webp_path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.LANCZOS)
    dx, dy = shift
    if abs(dx) > 0.001 or abs(dy) > 0.001:
        im = im.transform((W, H), Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.Resampling.BICUBIC)
    return np.asarray(im, dtype=np.float32)

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

def apply_micro_zoom(arr, global_t):
    # Subtle continuous architectural dolly push-in (1.000 -> 1.045)
    scale = 1.0 + 0.045 * global_t
    nw = int(round(W / scale))
    nh = int(round(H / scale))
    x0 = (W - nw) // 2
    y0 = (H - nh) // 2
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    crop = im.crop((x0, y0, x0 + nw, y0 + nh)).resize((W, H), Image.Resampling.LANCZOS)
    return crop

def blend_pair(a, b, t, pair_idx, yy, xx):
    s = float(smoothstep(t))
    if pair_idx == 0:
        # Stage 1 -> 2: Architectural CAD sweep left-to-right with crisp cyan beam
        edge = (xx - (s * 1.15 - 0.075)) / 0.08
        mask = 1.0 - smoothstep(edge)
        beam = np.exp(-((xx - (s * 1.15 - 0.075)) / 0.015) ** 2) * np.sin(math.pi * t)
        out = a * (1.0 - mask[..., None]) + b * mask[..., None]
        out += beam[..., None] * np.array([70.0, 210.0, 255.0], dtype=np.float32) * 0.55
        return out
    elif pair_idx == 1:
        # Stage 2 -> 3: Earthwork / grading radial reveal from parcel center
        r = np.sqrt(((xx - 0.5) * 1.2) ** 2 + ((yy - 0.58) * 1.4) ** 2)
        mask = 1.0 - smoothstep((r - s * 1.1) / 0.12)
        return a * (1.0 - mask[..., None]) + b * mask[..., None]
    elif pair_idx == 2:
        # Stage 3 -> 4: Excavation / foundation clean cross-dissolve
        return a * (1.0 - s) + b * s
    elif pair_idx == 3:
        # Stage 4 -> 5: Bottom-to-top structural steel erection rise
        inv_y = 1.0 - yy
        mask = 1.0 - smoothstep((inv_y - (s * 1.15 - 0.075)) / 0.14)
        return a * (1.0 - mask[..., None]) + b * mask[..., None]
    elif pair_idx == 4:
        # Stage 5 -> 6: Bottom-to-top curtain-wall cladding sweep
        inv_y = 1.0 - yy
        mask = 1.0 - smoothstep((inv_y - (s * 1.15 - 0.075)) / 0.12)
        return a * (1.0 - mask[..., None]) + b * mask[..., None]
    elif pair_idx == 5:
        # Stage 6 -> 7: Terminal-style glowing cyan/amber LiDAR scan top-to-bottom into Digital Twin
        pos = s * 1.16 - 0.08
        mask = 1.0 - smoothstep((yy - pos) / 0.06)
        beam = np.exp(-((yy - pos) / 0.014) ** 2) * np.sin(math.pi * t)
        out = a * (1.0 - mask[..., None]) + b * mask[..., None]
        out += beam[..., None] * np.array([90.0, 225.0, 255.0], dtype=np.float32) * 0.7
        return out
    else:
        # Stage 7 -> 8: Warm twilight dusk illumination sweep
        pos = s * 1.16 - 0.08
        mask = 1.0 - smoothstep((xx - pos) / 0.14)
        beam = np.exp(-((xx - pos) / 0.025) ** 2) * np.sin(math.pi * t)
        out = a * (1.0 - mask[..., None]) + b * mask[..., None]
        out += beam[..., None] * np.array([255.0, 195.0, 110.0], dtype=np.float32) * 0.35
        return out

def main():
    src_dir = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    imgs = [load_keyframe(src_dir, name, shift) for name, shift in STAGES]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yy /= float(H)
    xx /= float(W)

    # 8 stages -> 25 frames per stage slot (200 total). Hold keyframe cleanly at start of each stage, transition in last 60%.
    per_stage = TOTAL_FRAMES // len(STAGES)  # 25
    for idx in range(TOTAL_FRAMES):
        st = min(idx // per_stage, len(STAGES) - 1)
        local = (idx % per_stage) / float(per_stage - 1)
        if st == len(STAGES) - 1:
            arr = imgs[st]
        else:
            if local < 0.38:
                arr = imgs[st]
            else:
                t = (local - 0.38) / 0.62
                arr = blend_pair(imgs[st], imgs[st + 1], t, st, yy, xx)
        im = apply_micro_zoom(arr, idx / float(TOTAL_FRAMES - 1))
        im.save(os.path.join(out_dir, f"frame_{idx:03d}.webp"), "WEBP", quality=58, method=4)
    print(f"Generated {TOTAL_FRAMES} frames in {out_dir}")

if __name__ == "__main__":
    main()
