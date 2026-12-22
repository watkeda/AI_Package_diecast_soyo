import cv2
import numpy as np
from pathlib import Path
import TIS
import os

base_path = Path("/home/soyo/Documents/AIP/diecast_soyo/test/inside")
date_path = base_path/"0519"
os.makedirs(date_path, exist_ok=True)

Tis = TIS.TIS()
Tis.openDevice("49520200-v4l2", 2048, 2048, "30/1", TIS.SinkFormats.BGRA, False)

# カメラ設定（手動固定）
Tis.Set_Property("GainAuto","Off")
Tis.Set_Property("ExposureAuto", "Off")
Tis.Set_Property("TriggerMode","Off")

Tis.Set_Property("BalanceWhiteAuto", "Off")
Tis.Set_Property("BalanceWhiteRed", 1.95)
Tis.Set_Property("BalanceWhiteBlue", 1.84)
Tis.Set_Property("BalanceWhiteGreen", 1.00)

# 初期値
Tis.Set_Property("Gain",0)
Tis.Set_Property("ExposureTime", 7000)

Tis.Start_pipeline()

# --- UI: トラックバー ---
cv2.namedWindow("binary", cv2.WINDOW_NORMAL)
cv2.resizeWindow("binary", 700, 700)

def _nothing(x): pass

# 2値化閾値
cv2.createTrackbar("th",   "binary", 120, 255, _nothing)

# Gain: 0.0〜24.0 を想定（必要なら上限変えてOK）
# Trackbarはintしか扱えないので「×10」で小数にする
cv2.createTrackbar("gain_x10", "binary", int(0.0 * 10), 240, _nothing)

# ExposureTime(us): 100〜100000 を想定（0は危ないので下限を持つ）
cv2.createTrackbar("exp_us",   "binary", 7000, 100000, _nothing)

# 変更検知用
prev_gain_x10 = None
prev_exp_us = None

while True:
    try:
        if Tis.Snap_image(1):
            # ---- カメラパラメータ更新（変わった時だけ）----
            gain_x10 = cv2.getTrackbarPos("gain_x10", "binary")
            exp_us   = cv2.getTrackbarPos("exp_us", "binary")

            if gain_x10 != prev_gain_x10:
                gain = gain_x10 / 10.0
                try:
                    Tis.Set_Property("Gain", float(gain))
                    prev_gain_x10 = gain_x10
                except Exception as e:
                    print("Gain set error:", e)

            if exp_us != prev_exp_us:
                # 0や極端値回避
                exp_us = max(100, exp_us)
                try:
                    Tis.Set_Property("ExposureTime", int(exp_us))
                    prev_exp_us = exp_us
                except Exception as e:
                    print("Exposure set error:", e)

            # ---- 画像処理 ----
            img = Tis.Get_image()
            img_med = cv2.medianBlur(img, 3)
            img_gray = cv2.cvtColor(img_med, cv2.COLOR_BGRA2GRAY)

            th = cv2.getTrackbarPos("th", "binary")
            _, binary = cv2.threshold(img_gray, th, 255, cv2.THRESH_BINARY)

            resized = cv2.resize(img_med, (700, 700))
            resized_binary = cv2.resize(binary, (700, 700))

            # 表示にパラメータ文字を載せる（見失わない）
            show = resized.copy()
            cv2.putText(show, f"Gain={gain_x10/10:.1f}  Exp={exp_us}us  Th={th}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            cv2.imshow("med", show)
            cv2.imshow("binary", resized_binary)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    except Exception as e:
        print(e)

cv2.destroyAllWindows()
