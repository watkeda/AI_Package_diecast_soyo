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

            img_med = cv2.medianBlur(img_bgr, 7)
            
  
            img_gray = cv2.cvtColor(img_med,cv2.COLOR_BGRA2GRAY)

            _, binary_1 = cv2.threshold(img_gray, 80, 255, cv2.THRESH_BINARY)

            contours,_ = cv2.findContours(binary_1, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            # 半径つきでリスト化
            contour_infos = []

            for cnt in contours:
                (x, y), r = cv2.minEnclosingCircle(cnt)
                contour_infos.append((cnt, x, y, r))

            # 半径が大きい順に並べる
            contour_infos.sort(key=lambda v: v[3], reverse=True)

            # 半径が一番大きい輪郭
            cnt1, x1, y1, r1 = contour_infos[0]

            # 元画像と同じ高さ・幅の黒マスク
            mask_2 = np.zeros((binary_1.shape[1], binary_1.shape[0]), dtype=np.uint8)

            # 一番大きい輪郭の中を白で塗る
            cv2.drawContours(mask_2, [cnt1], -1, 255, thickness=-1)

            # 元画像にマスク適用：輪郭の外は黒
            masked_img = cv2.bitwise_and(img_copy, img_copy, mask=mask_2)


            

            _, binary_2 = cv2.threshold(img_gray, 250, 255, cv2.THRESH_BINARY)
            contours,_ = cv2.findContours(binary_2, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            contour_infos_2 = []

            for cnt in contours:
                (x, y), r = cv2.minEnclosingCircle(cnt)
                area = cv2.contourArea(cnt)
                contour_infos_2.append((cnt, x, y, r, area))

            contour_infos_2.sort(key=lambda v: v[4], reverse=True)

            # (x_c, y_c), r_c = cv2.minEnclosingCircle(contours[0])
            cnt1, x_c, y_c, r_c, a = contour_infos_2[2]
            print(a)
     

            draw_img = cv2.cvtColor(binary_2, cv2.COLOR_GRAY2BGR)

            # 輪郭を描画
            cv2.drawContours(draw_img, [cnt1], -1, (0, 0, 255), 2)

            cx,cy =int(x_c),int(y_c)
            # cx_r,cy_r = int(x*700/2048),int(y*700/2048)
            # cv2.ellipse(mask_2, (cx_r,cy_r), (300,300), 0, 0, 360, 255, thickness=-1)

            min_dist = float("inf")
            inner_point = None

            for point in cnt1:
                px, py = point[0]
                dist = np.hypot(px - cx, py - cy)
                if dist < min_dist:
                    min_dist = dist
                    inner_point = (px, py)

            angle_rad = np.arctan2(cy - inner_point[1], inner_point[0] - cx)
            angle_deg = np.degrees(angle_rad)

            rotation_needed = 90 - angle_deg
            rotation_matrix = cv2.getRotationMatrix2D((cx, cy), rotation_needed, 1.0)
            rotated_img = cv2.warpAffine(masked_img, rotation_matrix, (binary_2.shape[1], binary_2.shape[0]),  
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0))

            img_re = cv2.resize(rotated_img,(700,700))
            # img_re = cv2.resize(binary_2,(700,700))

    except Exception as e:

        print(e)
        img_re = cv2.resize(img_bgr,(700,700))
        
        
        
    cv2.imshow("rote",img_re)

    # cv2.imshow("b_1",binary_1)

    cv2.imshow("b_2",binary_2)
    cv2.imshow("img",draw_img)
    

    cv2.waitKey(1)

    


