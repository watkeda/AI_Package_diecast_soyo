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


class LINECAMERA():
    def __init__(self):

        self.root = tk.Tk()
        self.Tis = TIS.TIS()

        kernelsize = 21
        self.kernel = np.ones((kernelsize,kernelsize), np.uint8)

        self.CLC_max_lines = 6500
        self.MLC_max_lines = 3000

 

        self.make_UI()
        self.make_path()
        self.connect_arduino()

        #各カメラ開通
        self.open_general_camera()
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

    def connect_arduino(self):
        try:   
            self.ser = serial.Serial('/dev/ttyACM0',9600,timeout=0.1)
            print("arduino接続ok")
        
        except:
            pass


# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------





    def open_general_camera(self):
        try:
            self.Tis.openDevice("26520488-v4l2",2048,2048, "30/1", TIS.SinkFormats.BGRA,False)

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
            self.linecamera_color = self.open_by_serial("40698744")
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
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatio").SetValue(1.0)  

            # Green チャンネル
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatioSelector").SetValue("Green")
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatio").SetValue(0.89)

            # Blue チャンネル
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatioSelector").SetValue("Blue")
            self.linecamera_color.GetNodeMap().GetNode("BalanceRatio").SetValue(1.12)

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
            self.linecamera_mono = self.open_by_serial("25285327")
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
        try:
            self.ser.reset_input_buffer()   # 最初の1回だけ
            self.ser.write(b'linecamera_ok\n')
        except Exception as e:
            print(f"Arduino送信失敗: {e}")
            return
        self.ser.reset_input_buffer()
        self.recieve_ready_arduino(id)


    def recieve_ready_arduino(self, id):
     
        try:
            if self.ser.in_waiting > 0:
                response = self.ser.readline().decode(errors="ignore").strip()
                print("Arduino受信:", repr(response))

                if response == "ready_1":
                    self.start_capture(id)
                    return
        except Exception as e:
            print(f"Arduino受信エラー: {e}")
            return

        self.root.after(50, lambda: self.recieve_ready_arduino(id))

    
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
                line = line[900:2700, :, :]
         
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


        # キー探索
        line_y = 875
        pt1 = (0,line_y)
        pt2 = (7000,line_y)
        CLC_image_copy = CLC_image.copy()
        roi_line = cv2.line(CLC_image_copy, pt1, pt2, (0, 0, 0), thickness=40)
        # roi_line_2 = cv2.line(roi_line, (0,1640), (7000,1640), (0, 0, 0), thickness=40)

        img_gray = cv2.cvtColor(roi_line,cv2.COLOR_BGR2GRAY)
        erode = cv2.erode(img_gray,self.kernel,iterations = 1)
        opening = cv2.morphologyEx(img_gray, cv2.MORPH_OPEN, self.kernel)
        _, binary = cv2.threshold(erode, 65, 255, cv2.THRESH_BINARY)
        h, w = CLC_image.shape[:2] 
        print(h,w)
        roi = binary[line_y:1750,:].copy()
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # print(len(contours))
        cx_all = []
        roi_bgr = cv2.cvtColor(roi,cv2.COLOR_GRAY2BGR)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # print(f"全対象面積： {area}")
            cv2.drawContours(roi_bgr, [cnt], -1, (0,0,255), thickness=7)

            try:
                if 70000 < area < 150000 :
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
            CLC_crop = CLC_image[0:h,cx_all[0]:cx_all[1]]
            final = cv2.resize(CLC_crop,(2700,1800))
        except Exception as e:
            print(e)
            
        try:
            # cv2.imwrite(self.c_img_path_name,final)
            # cv2.imwrite(self.c_img_path_name,binary)
            cv2.imwrite(self.c_img_path_name,CLC_image)
            # cv2.imwrite(self.c_img_path_name,roi_bgr)



            # print("fin")
        except Exception as e:
            print(e)
            cv2.imwrite(self.c_img_path_name,CLC_image)


        self.ser.write(b'end\n')





    def capture_MLC(self):
        time.sleep(0.1)
        line_buffer = []
        skip_count = 40
        frame_count = 0


        while self.linecamera_mono.IsGrabbing():

            grab = self.linecamera_mono.RetrieveResult(50, pylon.TimeoutHandling_ThrowException)

            if grab.GrabSucceeded():
                line = grab.Array.T  
                # line = line[510:610, :]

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
