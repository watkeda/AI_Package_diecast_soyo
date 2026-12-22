import cv2
import numpy as np
import TIS
from pathlib import Path
import serial
import tkinter as tk
import threading
from math import atan2, degrees
from datetime import datetime
import time
from pypylon import pylon
import os
import re
from plc_comm_worker import PlcCommWorker
from tkinter import filedialog, messagebox
from kvhostlink import get_word_byte_bit, set_word_byte_bit


class LINECAMERA():
    def __init__(self):

        self.root = tk.Tk()
        self.Tis = TIS.TIS()

        kernelsize = 21
        self.kernel = np.ones((kernelsize,kernelsize), np.uint8)

        self.CLC_max_lines = 5000
        self.MLC_max_lines = 2500

 

        self.make_UI()
        self.make_path()
        self.connect_plc()

        #各カメラ開通
        # self.open_general_camera()
        self.open_linecamera_color()
        self.open_linecamera_mono()

        

        self.root.mainloop()




# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    def make_UI(self):
        self.root.geometry("400x200")
        btn_color = tk.Button(self.root,text="CLC撮影",command=lambda id=1 :self.ready_line_camera(id))
        btn_color.pack(pady=5)
        btn_mono = tk.Button(self.root,text="MLC撮影",command=lambda id=2 :self.ready_line_camera(id))
        btn_mono.pack(pady=5)

        btn_all = tk.Button(self.root,text="同時撮影",command=lambda id=3 :self.ready_line_camera(id))
        btn_all.pack(pady=5)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    def make_path (self):
        self.parent_dir = Path(__file__).parent.resolve()
        self.base_path = self.parent_dir/"test/linecamera"
        os.makedirs(self.base_path, exist_ok=True)

        self.time = datetime.now().strftime("%Y%m%d")
        self.date_path = self.base_path/self.time

        self.CLC_folder = self.date_path/"CLC"
        self.MLC_folder = self.date_path/"MLC"

        os.makedirs(self.CLC_folder, exist_ok=True)
        os.makedirs(self.MLC_folder, exist_ok=True)


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    def connect_plc(self):
        try:
            self.plc = PlcCommWorker("192.168.1.1", 8501)
            self.plc.start()
            # print("疑似接続")
            self.connect = True
            check_w0 = self.plc.read_word(0)
            print(f"check_w0 = {check_w0:016b}")
        except Exception as e:
            self.connect = False
            messagebox.showerror("エラー", f"PLCに接続できません\n{e}")
            return
        
        try:
            if self.connect:
                w0 = self.plc.read_word(0)
                w0 = set_word_byte_bit(w0, 0, 0, 1) # PC準備完了合図
                w0 = set_word_byte_bit(w0, 0, 7, 0) # 検査終了合図リセット
                self.plc.write_word(0, w0)
                print(f"connect_0 = {w0:016b}")
        except Exception as e:
            print(f"準備確認失敗：{e}")
            self.loop_stop = True
            return


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    def open_general_camera(self):
        try:
            self.Tis.openDevice("49520200-v4l2",2048,2048, "30/1", TIS.SinkFormats.BGRA,False)

            # カメラ設定
            self.Tis.Set_Property("GainAuto","Off")#
            self.Tis.Set_Property("Gain",0.0)
            self.Tis.Set_Property("ExposureAuto", "Off")
            self.Tis.Set_Property("ExposureTime", 7000)
            self.Tis.Set_Property("TriggerMode","Off")

            self.Tis.Set_Property("BalanceWhiteAuto", "Off")
            self.Tis.Set_Property("BalanceWhiteRed", 1.95)
            self.Tis.Set_Property("BalanceWhiteBlue", 1.84)
            self.Tis.Set_Property("BalanceWhiteGreen", 1.00)
            
            self.Tis.Start_pipeline()
        except:
            print("GC接続不可")




    # 指定シリアル番号のラインカメラ開通
    def open_by_serial(self,serial: str):
        factory = pylon.TlFactory.GetInstance()
        di = pylon.DeviceInfo()
        di.SetSerialNumber(serial)         
        cam = pylon.InstantCamera(factory.CreateDevice(di))
        cam.Open()

        cam.Height.SetValue(1) 
        cam.GainAuto.SetValue("Off")
        return cam


    # カラーラインカメラ開通
    def open_linecamera_color(self):
        try:
            self.linecamera_color = self.open_by_serial("40777514")
            self.linecamera_color.GetNodeMap().GetNode("ExposureTime").SetValue(300.0) 
            try:
                self.linecamera_color.GainSelector.SetValue("All")
            except: pass
            self.linecamera_color.GetNodeMap().GetNode("Gain").SetValue(5) 
            if self.linecamera_color.GetNodeMap().GetNode("AcquisitionLineRateEnable"):
                self.linecamera_color.GetNodeMap().GetNode("AcquisitionLineRateEnable").SetValue(True)
            self.linecamera_color.GetNodeMap().GetNode("AcquisitionLineRate").SetValue(3500.0)

            self.linecamera_color.PixelFormat.SetValue("RGB8")

        
            # Red チャンネル
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatioSelector").SetValue("Red")
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatio").SetValue(0.95)  

            # Green チャンネル
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatioSelector").SetValue("Green")
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatio").SetValue(1.0)

            # Blue チャンネル
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatioSelector").SetValue("Blue")
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatio").SetValue(1.16)

            self.conv = pylon.ImageFormatConverter()
            self.conv.OutputPixelFormat = pylon.PixelType_BGR8packed
            self.conv.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

            self.linecamera_color.StartGrabbing()


        except:
            print("カラーのラインカメラが接続できません")
            pass



    # モノクロラインカメラ開通
    def open_linecamera_mono(self):
        try:
            self.linecamera_mono = self.open_by_serial("25403939")
            self.linecamera_mono.GetNodeMap().GetNode("ExposureTimeAbs").SetValue(300.0) 
            self.linecamera_mono.GetNodeMap().GetNode("GainRaw").SetValue(256) 

            self.linecamera_mono.GetNodeMap().GetNode("AcquisitionLineRateAbs").SetValue(4000)
            self.linecamera_mono.StartGrabbing()


        except:
            print("モノクロのラインカメラが接続できません")
            pass


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------



    def ready_line_camera(self, id):
        # 画像ファイルの番号決定
        CLC_existing_files = os.listdir(self.CLC_folder)
        MLC_existing_files = os.listdir(self.MLC_folder)

        numbers = []

        for name in [*CLC_existing_files, *MLC_existing_files]:
            match = re.fullmatch(r"(\d+)\.png", name)
            if match:
                numbers.append(int(match.group(1)))

        next_num = max(numbers) + 1 if numbers else 1
        next_filename = f"{next_num}.png"

        # ファイル名
        self.c_img_path_name = self.CLC_folder / next_filename
        self.m_img_path_name = self.MLC_folder / next_filename


        self.read_PLC_trigger(id)

    def read_PLC_trigger(self, id):
        try:

            while True:

                read_ok = False
                for _ in range(5):
                    try:
                        w1 = self.plc.read_word(1)
                        read_ok = True
                        break
                    except Exception as e:
                        print(f"PLC読込異常: {e}")
                        time.sleep(0.05)
                if not read_ok:
                    continue
                
                pull_1_bit = get_word_byte_bit(w1, 0, 1)

                if pull_1_bit == 1:
                    read_ok = False
                    for _ in range(5):
                        try:
                            w0 = self.plc.read_word(0)
                            read_ok = True
                            break
                        except Exception as e:
                            print(f"PLC読込異常: {e}")
                            time.sleep(0.05)
                    if not read_ok:
                        continue

                    w0 = set_word_byte_bit(w0, 0, 1, 0)
                    w0 = set_word_byte_bit(w0, 0, 2, 0)
                    w0 = set_word_byte_bit(w0, 1, 0, 0)
                    w0 = set_word_byte_bit(w0, 1, 1, 0)
                    w0 = set_word_byte_bit(w0, 1, 2, 0)
                    w0 = set_word_byte_bit(w0, 1, 4, 0)

                    write_ok = False
                    for _ in range(5):
                        try:
                            print(f"w0:{w0:016b}")
                            self.plc.write_word(0, w0)
                            write_ok = True
                            break
                        except Exception as e:
                            print(f"PLC書込異常: {e}")
                            time.sleep(0.05)

                    if not write_ok:
                        continue

                    while True:
                        # print("検査開始待ち_1")
                        try:
                            w1 = self.plc.read_word(1)
                        except Exception as e:
                            print(f"PLC読込異常: {e}")
                            time.sleep(0.05)
                            continue

                        inspection_1_bit = get_word_byte_bit(w1, 0, 2)
                            
                        if inspection_1_bit == 1:
                            self.start_capture(id)
                            break
                        time.sleep(0.05)


        except Exception as e:
            print(e)
            return
    


    def start_capture(self,id):

        if id != 2:
            self.thread_capture_CLC = threading.Thread(target=self.capture_CLC, daemon=True)
            self.thread_capture_CLC.start()
        if id != 1:
            self.thread_capture_MLC = threading.Thread(target=self.capture_MLC, daemon=True)
            self.thread_capture_MLC.start()


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    def capture_CLC(self):
      
        line_buffer = []
        skip_count = 40
        frame_count = 0

        while self.linecamera_color.IsGrabbing():

            grab = self.linecamera_color.RetrieveResult(500, pylon.TimeoutHandling_ThrowException)

            if not grab.GrabSucceeded():
            # 失敗理由をログ
                try:
                    print("GrabFailed:", grab.GetErrorCode(), grab.GetErrorDescription())
                except Exception:
                    print("GrabFailed (no detail)")
                grab.Release()
                continue

            if grab.GrabSucceeded():
                img = self.conv.Convert(grab).GetArray() 
                line = np.transpose(img, (1, 0, 2))
                line = line[1150:2950, :, :]
                line = cv2.flip(line, 0)   # 上下反転
         
                frame_count += 1
                if frame_count <= skip_count:
                    grab.Release()
                    continue  # 最初の何枚かのフレームは捨てる

                # バッファに追加（古い行は削除）
                line_buffer.append(line)
                if len(line_buffer) > self.CLC_max_lines:
                    line_buffer.pop(0)

                    # 側面展開画像
                    CLC_image = np.hstack(line_buffer)
                    # self.CLC_image_gray = cv2.cvtColor(self.side_image, cv2.COLOR_BGR2GRAY)

                    grab.Release()
                    break

            grab.Release()

        try:
            # キー探索
            line_y = 875
            pt1 = (0,line_y)
            pt2 = (self.CLC_max_lines,line_y)
            CLC_image_copy = CLC_image.copy()
            roi_line = cv2.line(CLC_image_copy, pt1, pt2, (0, 0, 0), thickness=40)
            # roi_line_2 = cv2.line(roi_line, (0,1640), (7000,1640), (0, 0, 0), thickness=40)

            img_gray = cv2.cvtColor(roi_line,cv2.COLOR_BGR2GRAY)
            erode = cv2.erode(img_gray,self.kernel,iterations = 1)
            # opening = cv2.morphologyEx(img_gray, cv2.MORPH_OPEN, self.kernel)
            _, binary = cv2.threshold(erode, 75, 255, cv2.THRESH_BINARY)
            h, w = CLC_image.shape[:2] 
            # print(h,w)
            roi = binary[line_y:1700,:].copy()
            contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            print(len(contours))
            cx_all = []
            roi_bgr = cv2.cvtColor(roi,cv2.COLOR_GRAY2BGR)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                # print(f"全対象面積： {area}")
                cv2.drawContours(roi_bgr, [cnt], -1, (0,0,255), thickness=7)

                try:
                    if 60000 < area < 105000 :
                        print(area)
                        cv2.drawContours(roi_bgr, [cnt], -1, (0,255,0), thickness=5)
                        M = cv2.moments(cnt)
                        if M["m00"] != 0:   
                            cx = int(M["m10"] / M["m00"])  
                            cy = int(M["m01"] / M["m00"])  
                            # print("重心:", cx, cy)
                            cx_all.append(cx)
                except:
                    pass

            cx_all.sort()
            try:
                CLC_crop = CLC_image[0:h,cx_all[0]-35:cx_all[1]+35]
                final = cv2.resize(CLC_crop,(2300,1800))
            except Exception as e:
                print(e)
                final = CLC_image
        except:
            pass

        # save_image = cv2.cvtColor(CLC_image,cv2.COLOR_BGR2BGR)    
        # print(CLC_image.shape)
        try:
            # cv2.imwrite(self.c_img_path_name,final)
            cv2.imwrite(self.c_img_path_name,binary)
            # cv2.imwrite(self.c_img_path_name,CLC_image)
            # cv2.imwrite(self.c_img_path_name,roi_bgr)

        except Exception as e:
            print(e)
            cv2.imwrite(self.c_img_path_name,binary)


        w0 = self.plc.read_word(0)
        w0 = set_word_byte_bit(w0, 0, 1, 1) # 1_取り出しOK合図
        w0 = set_word_byte_bit(w0, 0, 3, 1)
        w0 = set_word_byte_bit(w0, 0, 2, 1)
        self.plc.write_word(0, w0)
       
        





    def capture_MLC(self):
        time.sleep(0.1)
        line_buffer = []
        skip_count = 40
        frame_count = 0


        while self.linecamera_mono.IsGrabbing():

            grab = self.linecamera_mono.RetrieveResult(50, pylon.TimeoutHandling_ThrowException)

            if grab.GrabSucceeded():
                line = grab.Array.T  
                line = line[1125:1225, :]
                line = cv2.flip(line, 0) 

                frame_count += 1
                if frame_count <= skip_count:
                    grab.Release()
                    continue  # 最初の何枚かのフレームは捨てる

                # バッファに追加（古い行は削除）
                line_buffer.append(line)
                if len(line_buffer) > self.MLC_max_lines:
                    line_buffer.pop(0)

                    # 側面展開画像
                    MLC_image = np.hstack(line_buffer)
                    MLC_image = cv2.flip(MLC_image, 0)
       
                    break

            grab.Release()


        cv2.imwrite(self.m_img_path_name,MLC_image)



# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------



if __name__ == "__main__":
    LINECAMERA()
