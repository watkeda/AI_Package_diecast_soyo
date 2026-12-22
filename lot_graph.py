"""複数ロットの異常度・突出度を1つのグラフで比較する。

使い方（AI_Package_diecast_soyo フォルダで実行）:
    python lot_graph.py --model Train_datas/20261222_120000 \
        --data lotA良品=path/to/lotA_good \
        --data lotB良品=path/to/lotB_good \
        --data 欠陥品=path/to/ng \
        --t-high 5.0 --t-prominence 2.0 \
        --out lot_graph.png

上段: 画像ごとの最大スコア（異常度）
下段: 画像ごとの突出度（最大値-中央値）
横軸は各グループ内の画像番号。CSVも同時に出力する。
動作確認だけ: python lot_graph.py --selftest
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prominence import prominence_scores

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
COLORS = [(46, 140, 70), (220, 130, 30), (200, 50, 45), (31, 95, 153),
          (140, 80, 180), (0, 150, 160), (160, 110, 40), (90, 90, 90)]


def inner_region(amap, edge_ratio=0.10):
    h, w = amap.shape[:2]
    my, mx = int(h * edge_ratio), int(w * edge_ratio)
    if my * 2 >= h or mx * 2 >= w:
        return amap
    return amap[my:h - my, mx:w - mx]


def analyze_folder(model, size, folder):
    from data import StreamingDataset
    transform = StreamingDataset(size).transform
    rows = []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(IMAGE_EXTS):
            continue
        img = Image.open(os.path.join(folder, name)).convert("RGB").resize(size)
        amap, _ = model.predict(transform(img).unsqueeze(0), size)
        amap = inner_region(amap.squeeze().detach().cpu().numpy())
        row = prominence_scores(amap)
        row["file"] = name
        rows.append(row)
    return rows


def load_model(model_folder):
    import torch
    pth = [f for f in os.listdir(model_folder) if f.endswith(".pth")]
    if not pth:
        raise FileNotFoundError(f"{model_folder} に .pth がありません")
    model = torch.load(os.path.join(model_folder, pth[0]),
                       map_location=torch.device("cpu"))
    size = None
    train_images = os.path.join(model_folder, "train_images")
    if os.path.isdir(train_images):
        imgs = sorted(f for f in os.listdir(train_images)
                      if f.lower().endswith(IMAGE_EXTS))
        if imgs:
            with Image.open(os.path.join(train_images, imgs[0])) as im:
                size = im.size
    return model, size


def _font(size):
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_graph(groups, out_path, t_high=None, t_prominence=None):
    """groups: {グループ名: [row,...]}。上段=最大スコア、下段=突出度。"""
    W, H = 1600, 1100
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    title_f, label_f, small_f = _font(34), _font(26), _font(22)
    d.text((50, 25), "ロット別 異常度・突出度 比較", font=title_f, fill=(30, 34, 40))
    # 凡例
    x = 50
    for i, name in enumerate(groups):
        c = COLORS[i % len(COLORS)]
        d.line([x, 95, x + 50, 95], fill=c, width=5)
        d.text((x + 60, 80), name, font=label_f, fill=(30, 34, 40))
        x += 70 + int(d.textlength(name, font=label_f)) + 40
    panels = [("最大スコア（異常度）", "max", t_high, "閾値上 T_high"),
              ("突出度（最大値 − 中央値）", "prominence", t_prominence, "突出閾値")]
    max_n = max((len(v) for v in groups.values()), default=1)
    for pi, (title, key, thr, thr_label) in enumerate(panels):
        x0, y0, x1, y1 = 110, 150 + pi * 470, W - 60, 560 + pi * 470
        vals = [r[key] for rows in groups.values() for r in rows]
        vmax = max(vals + ([thr] if thr else []) + [1.0]) * 1.15
        d.text((x0, y0 - 42), title, font=label_f, fill=(30, 34, 40))
        d.rectangle([x0, y0, x1, y1], outline=(150, 150, 150), width=2)
        for g in range(6):
            v = vmax * g / 5
            y = y1 - (y1 - y0) * g / 5
            d.line([x0, y, x1, y], fill=(230, 230, 230), width=1)
            d.text((x0 - 78, y - 13), f"{v:.1f}", font=small_f, fill=(90, 98, 108))
        if thr:
            y = y1 - (y1 - y0) * thr / vmax
            for xx in range(x0, x1, 24):
                d.line([xx, y, xx + 14, y], fill=(200, 50, 45), width=3)
            d.text((x1 - 260, y - 34), f"{thr_label} {thr}", font=small_f,
                   fill=(200, 50, 45))
        for i, (name, rows) in enumerate(groups.items()):
            c = COLORS[i % len(COLORS)]
            pts = []
            for j, r in enumerate(rows):
                px = x0 + (x1 - x0) * (j / max(max_n - 1, 1))
                py = y1 - (y1 - y0) * r[key] / vmax
                pts.append((px, py))
            if len(pts) > 1:
                d.line(pts, fill=c, width=4)
            for px, py in pts:
                d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=c)
        d.text((x1 - 220, y1 + 8), "画像番号 →", font=small_f, fill=(90, 98, 108))
    im.save(out_path)
    return out_path


def selftest():
    rng = np.random.default_rng(0)
    groups = {}
    for name, base, peak in (("lotA良品", 2.0, 0.0), ("lotB良品", 4.0, 0.0),
                             ("欠陥品", 3.0, 4.0)):
        rows = []
        for i in range(12):
            amap = base + rng.normal(0, 0.15, (200, 200))
            if peak:
                amap[90:100, 90:100] += peak
            row = prominence_scores(inner_region(amap))
            row["file"] = f"{name}_{i}.png"
            rows.append(row)
        groups[name] = rows
    draw_graph(groups, "lot_graph_selftest.png", t_high=5.0, t_prominence=2.0)
    good = max(r["prominence"] for n, rows in groups.items() if "良品" in n for r in rows)
    ng = min(r["prominence"] for r in groups["欠陥品"])
    print(f"良品突出度 最大 {good:.2f} / 欠陥品突出度 最小 {ng:.2f}")
    assert ng > good
    print("selftest OK: lot_graph_selftest.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--data", action="append", default=[])
    p.add_argument("--out", default="lot_graph.png")
    p.add_argument("--t-high", type=float)
    p.add_argument("--t-prominence", type=float)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        selftest(); return
    if not args.model or not args.data:
        p.error("--model と --data（1つ以上）が必要です。動作確認は --selftest")
    model, size = load_model(args.model)
    if size is None:
        p.error("train_images から画像サイズを取得できませんでした")
    groups = {}
    for spec in args.data:
        name, sep, folder = spec.partition("=")
        if not sep:
            p.error(f"--data は グループ名=フォルダ 形式です: {spec}")
        groups[name] = analyze_folder(model, size, folder)
        print(f"{name}: {len(groups[name])}枚")
    draw_graph(groups, args.out, args.t_high, args.t_prominence)
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "file", "max", "median", "mad", "prominence", "robust_z"])
        for name, rows in groups.items():
            for r in rows:
                w.writerow([name, r["file"], r["max"], r["median"], r["mad"],
                            r["prominence"], r["robust_z"]])
    print(f"グラフ: {args.out} / CSV: {csv_path}")


if __name__ == "__main__":
    main()
