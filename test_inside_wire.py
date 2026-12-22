import cv2
import numpy as np
from pathlib import Path
import TIS
import time
import os


# base_path = Path("/home/soyo/Documents/AIP/diecast_soyo/test/inside")
# date_path = base_path/"0519"
# os.makedirs(date_path, exist_ok=True)

# img_path = "/home/soyo/Documents/AIP/diecast_soyo/test/inside/0519/1_1.jpg"

# img = cv2.imread(img_path)
# img_resized = cv2.resize(img,(1750,50))
# img_gray = cv2.cvtColor(img_resized,cv2.COLOR_BGRA2GRAY)
# _, binary = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)


Tis = TIS.TIS()
# Tis.openDevice("49520200-v4l2",2048,2048, "30/1", TIS.SinkFormats.BGRA,False)
Tis.openDevice("12620115-v4l2",2048,2048, "30/1", TIS.SinkFormats.BGRA,False)


# カメラ設定
Tis.Set_Property("GainAuto","Off")#
Tis.Set_Property("Gain",0.0)
Tis.Set_Property("ExposureAuto", "Off")
Tis.Set_Property("ExposureTime", 10000)
Tis.Set_Property("TriggerMode","Off")

Tis.Set_Property("BalanceWhiteAuto", "Off")
Tis.Set_Property("BalanceWhiteRed", 1.95)
Tis.Set_Property("BalanceWhiteBlue", 1.84)
Tis.Set_Property("BalanceWhiteGreen", 1.00)

Tis.Start_pipeline()

kernelsize = 5
kernel = np.ones((kernelsize,kernelsize), np.uint8)
kernelsize_mo = 5
kernel_mo = np.ones((kernelsize_mo,kernelsize_mo), np.uint8)


# mask = np.zeros((700, 700), dtype=np.uint8) 
# cv2.ellipse(mask, (320,350), (155,155), 0, 0, 360, 255, thickness=-1)
# mask_2 = np.zeros((700, 700), dtype=np.uint8) 
# cv2.ellipse(mask_2, (320,350), (210,210), 0, 0, 360, 255, thickness=-1)

mask = np.zeros((900, 900), dtype=np.uint8)

# 外側を白で塗る
cv2.ellipse(mask, (441,447), (430,430), 0, 0, 360, 255, thickness=-1)

# 内側を黒で抜く
# cv2.ellipse(mask, (441,447), (200,200), 0, 0, 360, 0, thickness=-1)



while True:
    try:
        ok = Tis.Snap_image(0.1)
        if ok:
            raw = Tis.Get_image()
            if raw is not None and len(raw.shape) == 2:
                img = cv2.cvtColor(raw, cv2.COLOR_BayerRG2RGB)
            else:
                img = raw
                
            img_crop = img[440:1540, 520:1620]

            img_copy = img_crop.copy()
        
            if img_copy.ndim == 3 and img_copy.shape[2] == 4:
                img_bgr = cv2.cvtColor(img_copy, cv2.COLOR_BGRA2BGR)
            else:
                img_bgr = img_copy

            # masked = cv2.bitwise_and(img_bgr,img_bgr,mask = mask)

            img_med = cv2.medianBlur(img_bgr, 11)
            
  
            img_gray = cv2.cvtColor(img_med,cv2.COLOR_BGRA2GRAY)

            _, binary = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)

            # kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            # binary_close = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            contours,_ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            # 半径つきでリスト化
            contour_infos = []

            for cnt in contours:
                (x, y), r = cv2.minEnclosingCircle(cnt)
                contour_infos.append((cnt, x, y, r))

            # 半径が大きい順に並べる
            contour_infos.sort(key=lambda v: v[3], reverse=True)

            cnt1, x1, y1, r1 = contour_infos[1]

            # 元画像と同じ高さ・幅の黒マスク
            mask_2 = np.zeros((binary.shape[1], binary.shape[0]), dtype=np.uint8)

            # 一番大きい輪郭の中を白で塗る
            cv2.drawContours(mask_2, [cnt1], -1, 255, thickness=-1)

            # 元画像にマスク適用：輪郭の外は黒
            masked_img = cv2.bitwise_and(img_copy, img_copy, mask=mask_2)

            # cnt2, x_c, y_c, r_c = contour_infos[2]

            # # print(x_c, y_c, r_c)

            draw_img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

            # # 輪郭を描画
            cv2.drawContours(draw_img, [cnt1], -1, (0, 0, 255), 2)

            img_re = cv2.resize(img_bgr,(700,700))
            # img_re = cv2.resize(binary,(700,700))

            # img_for_inspection = cv2.bitwise_and(img_re,img_re,mask = mask_2)
            # img_for_inspection = cv2.resize(img_bgr,(700,700))

    except Exception as e:

        print(e)
        img_re = cv2.resize(binary,(700,700))
        
        
    b = cv2.resize(draw_img,(700,700))
    cv2.imshow("rotes",img_re)
    cv2.imshow("b",b)
    # cv2.imshow("img",img_bgr)
    # cv2.imshow("draw",draw_img)


    cv2.waitKey(1)

    


