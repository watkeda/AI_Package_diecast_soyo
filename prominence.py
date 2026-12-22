"""異常スコアマップから「突出度」を計算する。

突出度 = 最大スコア - 中央値
ロット差でマップ全体が底上げされても、欠陥部の局所的な突出は残る。
あわせて MAD によるロバスト標準化値も返す。
"""
import numpy as np


def prominence_scores(score_map):
    """score_map: 2次元配列。戻り値 dict(max, median, mad, prominence, robust_z)"""
    a = np.asarray(score_map, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"max": 0.0, "median": 0.0, "mad": 0.0,
                "prominence": 0.0, "robust_z": 0.0}
    mx = float(a.max())
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    prom = mx - med
    # MAD=0 のときは突出度そのものを返す（割り算回避）
    z = prom / (1.4826 * mad) if mad > 1e-9 else prom
    return {"max": mx, "median": med, "mad": mad,
            "prominence": float(prom), "robust_z": float(z)}


def is_prominent(score_map, t_prominence):
    """t_prominence<=0 は無効（従来判定のみ）。"""
    if not t_prominence or float(t_prominence) <= 0:
        return False
    return prominence_scores(score_map)["prominence"] >= float(t_prominence)
