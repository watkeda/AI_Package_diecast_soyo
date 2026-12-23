# 20261223
# ワークシェルの円形マスク生成（結線側）
# 従来は「暗い部分を白にした二値画像で、半径が2番目に大きい輪郭」を
# シェルとみなしていたが、暗い溝の弧が2番目になる場合があり、
# 細い弧状のマスクになってしまうことがあった。
# 本モジュールでは明るいシェル側を白にし、最大輪郭から
# 外れ値（下部の突起など）を除いた円フィットで中心と半径を求める。
import math
import os

import cv2
import numpy as np


def _fit_circle(points):
    """輪郭点群に円をフィットし、外れ値を除いて再フィットする。"""
    pts = points.astype(np.float64)
    cx = cy = r = None
    for _ in range(5):
        x, y = pts[:, 0], pts[:, 1]
        a = np.c_[2 * x, 2 * y, np.ones(len(x))]
        b = x * x + y * y
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        cx, cy, c = sol
        r = math.sqrt(max(c + cx * cx + cy * cy, 0.0))
        dist = np.abs(np.hypot(x - cx, y - cy) - r)
        keep = dist < 8.0
        if keep.all() or keep.sum() < 100:
            break
        pts = pts[keep]
    return cx, cy, r


def make_shell_circle_mask(img_bgr, threshold=50, debug_prefix=None):
    """シェル部分だけの円形マスクと中心・半径を返す。

    戻り値: (mask, cx, cy, r)
    シェルらしい輪郭が見つからない場合は ValueError を送出する。
    """
    img_med = cv2.medianBlur(img_bgr, 11)
    img_gray = cv2.cvtColor(img_med, cv2.COLOR_BGR2GRAY)

    # 明るいシェル側を白にする（従来の INV とは逆）
    _, binary = cv2.threshold(img_gray, threshold, 255, cv2.THRESH_BINARY)
    # 暗い溝で途切れる部分をつなぐ
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("シェルの輪郭が見つかりません")

    # 面積が最大の輪郭をシェルとする（半径順の2番目、という選び方はしない）
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    h, w = img_bgr.shape[:2]

    cx, cy, r = _fit_circle(cnt[:, 0, :])

    # 想定外の輪郭を掴んでいないか検証する
    if not (0.35 * min(h, w) < r < 0.55 * min(h, w)):
        raise ValueError(f"シェル半径が想定外です: r={r:.0f}")
    if abs(cx - w / 2) > 0.15 * w or abs(cy - h / 2) > 0.15 * h:
        raise ValueError(f"シェル中心が想定外です: cx={cx:.0f}, cy={cy:.0f}")
    # 輪郭面積が円面積と大きく違う場合は弧や帯を掴んでいる
    if not (0.85 < area / (math.pi * r * r) < 1.15):
        raise ValueError(
            f"シェル輪郭が円らしくありません: area={area:.0f}, r={r:.0f}"
        )

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (int(round(cx)), int(round(cy))), int(round(r)), 255, -1)

    if debug_prefix:
        os.makedirs(os.path.dirname(debug_prefix) or '.', exist_ok=True)
        # 確認用画像: 二値化 / マスク / 円を重ねた画像 / マスク適用後
        cv2.imwrite(debug_prefix + "_binary.png", binary)
        cv2.imwrite(debug_prefix + "_mask.png", mask)
        overlay = img_bgr.copy()
        cv2.circle(overlay, (int(round(cx)), int(round(cy))),
                   int(round(r)), (0, 0, 255), 4)
        cv2.drawMarker(overlay, (int(round(cx)), int(round(cy))),
                       (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
        cv2.imwrite(debug_prefix + "_overlay.png", overlay)
        cv2.imwrite(debug_prefix + "_masked.png",
                    cv2.bitwise_and(img_bgr, img_bgr, mask=mask))

    return mask, int(round(cx)), int(round(cy)), r
