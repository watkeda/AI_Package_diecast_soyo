from TIS import TIS, SinkFormats
import cv2
import customtkinter as ctk
from gi.repository import Gst
from tkinter import messagebox



class Camera:
    def __init__(self, parent, done):
        self.done = done
        self.Tis = TIS()

        self.root = parent
        self.pipeline = False

        # 初期パラメータ
        self.gain = 0.0
        self.exposure_time = 10000
        self.white_balance_red = 1.95
        self.white_balance_blue = 1.84
        self.white_balance_green = 1.00

        self.resolution_size = (0, 0)  # 初期値

        self.cameras = self.get_camera_list()

        # self.start_camerea_choice()

    # カメラ初期選択

    def start_camerea_choice(self):

        if self.cameras:
            self.camera_choice = ctk.CTkToplevel(self.root)
            self.camera_choice.title("カメラ設定")

            window_width = 300  # カメラ選択ウィンドウの幅
            window_height = 330  # カメラ選択ウィンドウの高さ

            # PCモニターのサイズ
            screen_width = self.root.winfo_screenwidth()  # モニターの横幅
            screen_height = self.root.winfo_screenheight()  # モニターの縦幅

            # 画面中央の位置計算
            self.position_x = (screen_width // 2) - (window_width // 2)
            self.position_y = (screen_height // 2) - (window_height // 2)

            # ィンドウのサイズと位置を設定
            self.camera_choice.geometry(f"{window_width}x{window_height}+{self.position_x}+{self.position_y}")
            # カメラ起動画面最前面固定
            self.camera_choice.lift()
            self.camera_choice.focus_force()
            self.camera_choice.attributes("-topmost", True)

            # カメラ選択用
            ctk.CTkLabel(self.camera_choice, text="カメラを選択", font=("Arial", 15, "bold")).pack(padx=10, pady=5)

            self.camera_combobox = ctk.CTkComboBox(
                self.camera_choice,
                values=self.cameras,
                state="readonly",
                width=250
            )
            self.camera_combobox.pack(padx=5)

            # 解像度取得用ボタン
            ctk.CTkButton(self.camera_choice, text="解像度を取得",
                          fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial", 15, "bold"),
                          height=35,
                          command=self.get_resolutions
                          ).pack(padx=10, pady=6)
            # 空白
            ctk.CTkLabel(self.camera_choice, text="",).pack(padx=10, pady=1)

            # 解像度選択用
            ctk.CTkLabel(self.camera_choice, text="解像度を選択", font=("Arial", 15, "bold")).pack(padx=10, pady=5)
            self.resolution_combobox = ctk.CTkComboBox(
                self.camera_choice,
                state="readonly",
                width=250,
                command=self.on_resolution_selected
            )
            self.resolution_combobox.pack(padx=5)

            # フレームレート選択用
            ctk.CTkLabel(self.camera_choice, text="フレームレートを選択", font=("Arial", 15, "bold")).pack(padx=10, pady=5)
            self.fps_combobox = ctk.CTkComboBox(
                self.camera_choice,
                state="readonly",
                width=250
            )
            self.fps_combobox.pack(padx=10)

            # カメラ起動用ボタン
            ctk.CTkButton(self.camera_choice, text="カメラを開く",
                          fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial", 15, "bold"),
                          height=40,
                          command=self.open_camera
                          ).pack(padx=10, pady=5)

            self.set_camera_name(self.cameras[0])

    # カメラリスト取得

    def get_camera_list(self):
        try:
            monitor = Gst.DeviceMonitor.new()
            monitor.add_filter("Video/Source/tcam")
            self.camera_list = []
            for device in monitor.get_devices():
                struc = device.get_properties()
                model = struc.get_string("model")
                serial = struc.get_string("serial")
                device_type = struc.get_string("type")

                self.camera_list.append(f"{model} ({serial}-{device_type})")

            return self.camera_list

        except Exception as e:
            print(e)
            self.camera_list = None

    def set_camera_name(self, name=None):
        # 初期選択値
        self.camera_combobox.set(name)

    # 解像度取得
    def get_resolutions(self, name=None):
        if name:
            selected_camera = name
        else:
            selected_camera = self.camera_combobox.get()
        print(selected_camera)
        if not selected_camera:
            messagebox.showwarning("エラー", "カメラを選択してください")
            return

        serial = selected_camera.split("(")[-1][:-1]  # シリアル番号を取得
        self.Tis.serialnumber = serial
        print(self.Tis.serialnumber)

        formats = self.Tis.createFormats()

        resolutions = set()  # 解像度のリストを取得
        self.supported_formats = set()  # 使用可能なフォーマットを保存

        for fmt_name, fmt in formats.items():
            self.supported_formats.add(fmt_name)  # フォーマットを保存
            for res in fmt.res_list:
                width, height = res.width, res.height

                # print(f"Checking: {width}x{height} (Type: {type(width)}, {type(height)})")

                # GstIntRange なら範囲の最小値を使用
                if isinstance(width, Gst.IntRange):
                    width = width.start  # 最小値を使用
                if isinstance(height, Gst.IntRange):
                    height = height.start  # 最小値を使用

                try:
                    resolutions.add(f"{width}x{height}")
                except Exception as e:
                    print(
                        f"Exception occurred: {e} (Width: {width}, Height: {height}, Type: {type(width)}, {type(height)})")

        sorted_resolutions = sorted(resolutions, key=lambda x: (int(x.split('x')[0]), int(x.split('x')[1])))

        # カメラがモノクロかどうかを判定
        self.is_monochrome = "GRAY8" in self.supported_formats or "GRAY16_LE" in self.supported_formats

        # Combobox に解像度リストを設定
        self.resolution_combobox.configure(values=sorted_resolutions)

        if sorted_resolutions:
            self.resolution_combobox.set(sorted_resolutions[0])

            self.set_resolution(sorted_resolutions[0])
            self.on_resolution_selected()

    # フレームレート取得
    def set_resolution(self, resolution):

        formats = self.Tis.createFormats()
        width, height = map(int, resolution.split("x"))

        # フレームレートリストを取得
        fps_list = []
        for fmt in formats.values():
            for res in fmt.res_list:
                if res.width == width and res.height == height:
                    fps_list = res.fps  # 適切なフレームレートリストを取得
                    break

        self.fps_combobox.configure(values=fps_list)

        if fps_list:
            self.fps_combobox.set(fps_list[0])

    # カメラを開く

    def open_camera(self):
        resolution = self.resolution_combobox.get()
        fps = self.fps_combobox.get()

        if not resolution or not fps:
            messagebox.showwarning("エラー", "解像度とフレームレートを選択してください")
            return

        if self.pipeline == True:
            self.Tis.Stop_pipeline()

        width, height = map(int, resolution.split("x"))

        if self.is_monochrome:
            sink_format = SinkFormats.GRAY8  # もしくは SinkFormats.GRAY16_LE
        else:
            sink_format = SinkFormats.RGGB

        self.Tis.openDevice(self.Tis.serialnumber, width, height, fps, sink_format, False)

        self.setup_camera()

        if hasattr(self, "camera_choice") and self.camera_choice.winfo_exists():
            self.camera_choice.destroy()

    # カメラ設定

    def setup_camera(self):

        # 設定適用
        self.Tis.Set_Property("GainAuto", "Off")
        self.Tis.Set_Property("Gain", self.gain)
        self.Tis.Set_Property("ExposureAuto", "Off")
        self.Tis.Set_Property("ExposureTime", self.exposure_time)
        self.Tis.Set_Property("TriggerMode", "Off")

        # print("requested exposure_time:", self.exposure_time)
        # print("actual ExposureTime:", self.Tis.Get_Property("ExposureTime"))

        if not self.is_monochrome:
            self.Tis.Set_Property("BalanceWhiteAuto", "Off")
            self.Tis.Set_Property("BalanceWhiteRed", self.white_balance_red)
            self.Tis.Set_Property("BalanceWhiteBlue", self.white_balance_blue)
            self.Tis.Set_Property("BalanceWhiteGreen", self.white_balance_green)

        self.Tis.Start_pipeline()
        self.pipeline = True

        self.done()

    def on_resolution_selected(self, event=None):
        selected_text = self.resolution_combobox.get()  # 例: "1920 × 1080"

        if not selected_text:
            return

        # "1920 × 1080" → (1920, 1080) に変換
        width, height = map(int, selected_text.split("x"))
        self.resolution_size = (width, height)
        print(self.resolution_size)

    def cleanup(self):
        try:
            self.Tis.Stop_pipeline()
        except Exception as e:
            print(f"Stop_pipeline error: {e}")

        try:
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"cv2 destroy error: {e}")


    def open_camera_default(self):
        try:
            # print(dir(SinkFormats))
            
            self.Tis.openDevice("12620115-v4l2", 2048, 2048, "30/1", SinkFormats.RGGB, False)  
            # self.Tis.openDevice("30120160-v4l2",2048,2048, "30/1", SinkFormats.RGGB,False)

            self.resolution_size = 2048, 2048
            self.is_monochrome = None

            # カメラ設定
            self.Tis.Set_Property("GainAuto", "Off")
            self.Tis.Set_Property("Gain", self.gain)
            self.Tis.Set_Property("ExposureAuto", "Off")
            self.Tis.Set_Property("ExposureTime", self.exposure_time)
            self.Tis.Set_Property("TriggerMode", "Off")

            self.Tis.Set_Property("BalanceWhiteAuto", "Off")
            self.Tis.Set_Property("BalanceWhiteRed", 1.95)
            self.Tis.Set_Property("BalanceWhiteBlue", 1.84)
            self.Tis.Set_Property("BalanceWhiteGreen", 1.00)

            

            ok = self.Tis.Start_pipeline()
            if not ok:
                if hasattr(self, "camera_choice") and self.camera_choice.winfo_exists():
                    self.camera_choice.destroy()
                raise RuntimeError("Start_pipeline failed")
            self.pipeline = True

            self.done()

        except Exception as e:
            print(f"カメラ接続不可:{e}")
            messagebox.showerror(
                "カメラ接続エラー",
                "エリアカメラの接続に失敗しました。\n"
                "USBを差し直してソフトを再起動してください。"
            )
            self.done()
            # self.start_camerea_choice()
