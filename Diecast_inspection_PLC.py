#!/usr/bin/env python3

# 20261030
# NGを良品判定したときの"green"カラーコード異常でTclエラー→修正
# 作業者判断を求めるときのウィンドウ２重表示を修正

# 20261110分岐
# 側面ネジ部のみ切り出して検査２の内容を置き換え
# 20261112
# ネジ部にコントラストをかけるよう変更

# 20261223------------------------------------------
# set設定値変更ウィンドウ内
# 異常値比較、異常値突出部の評価（仮）

# 検査４　マスク方式変更
# 輪郭が途切れないよう、最初に大きくつなげる方法

# 検査１　edgeマスク割合を変更
# ネジ上端の余分なNGが多いため

# 検査４，５　端は黒背景と金属の境界で異常値が跳ねやすいため評価から外す
# 結線側・嵌合側の判定に、検査1〜3と同様の端マスク（四隅無視）を追加
# ・左右上下3%の異常値を評価から外す。比率は各判定部分に
#   検査ごとの固定値（edge_ratio_x / edge_ratio_y）として記載

import cv2
import numpy as np
from PIL import Image,ImageTk,ImageDraw
import PIL.ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox,ttk,PhotoImage,TclError,simpledialog
from TIS import TIS, SinkFormats
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
import os
from torchvision import transforms
from models import PatchCore
from utils import get_tqdm_params,GaussianBlur
import torch
from torch.utils.data import DataLoader
from data import StreamingDataset
import matplotlib.pyplot as plt
import pickle
import shutil
from datetime import datetime
import threading
from utils import PROGRESS_STATUS, TOTAL_BATCHES,PROGRESS_STATUS_2, TOTAL_BATCHES_2
import time
import math
import socket
from pathlib import Path
import json
from collections import defaultdict
import serial
import customtkinter as ctk
from pypylon import pylon
import re
import subprocess
import tempfile
import csv

from camera import Camera
from progressbar import ProgressPopup
from chart import Chart
from pad import Pad
from calc import Threshold
from plc_comm_worker import PlcCommWorker
from kvhostlink import get_word_byte_bit, set_word_byte_bit
import sounddevice as sd
from prominence import prominence_scores
from prominence_window import ProminenceWindow
from shell_mask import make_shell_circle_mask

# global変数


num = 5
rows = 5  # 閾値上/下/許容面積/許容個数/突出閾値


main_title = "ダイカスト検査"




# =====================================================================================================================================================================================
# =====================================================================================================================================================================================
# =====================================================================================================================================================================================
# =====================================================================================================================================================================================




class UI:
    def __init__(self):
        # 親のパス
        self.parent_dir = Path(__file__).parent.resolve()
        # アイコンのパス
        self.icon_path = self.parent_dir/"icon"
        # 結果画像のパス
        self.result_path = self.parent_dir/"Result_datas"
        # 条件保存のパス
        self.conditions_path = self.parent_dir/"Conditions"
        # 学習データのパス
        self.train_path = self.parent_dir/"Train_datas"
        # 必要画像の保存パス
        self.img_folder_path = self.parent_dir/"Images"
        # フロー保存のパス
        self.flow_path = self.parent_dir/"flow"
        # サンプル保存のパス
        self.sample_path = self.parent_dir/"samples"
        # セット保存のパス
        self.set_path = self.parent_dir/"set"

        # 画像保存用の記憶用パス
        self.last_save_img_path = self.parent_dir
        # 画像アップロードの記憶用パス
        self.last_uplord_img_path = self.parent_dir

        os.makedirs(self.result_path, exist_ok=True)
        os.makedirs(self.conditions_path, exist_ok=True)
        os.makedirs(self.train_path, exist_ok=True)
        os.makedirs(self.img_folder_path, exist_ok=True)
        os.makedirs(self.flow_path, exist_ok=True)
        os.makedirs(self.sample_path, exist_ok=True)
        os.makedirs(self.set_path, exist_ok=True)


        # 検証画像の保存場所
        self.result_path_temp = self.result_path/"temp"
        os.makedirs(self.result_path_temp, exist_ok=True)


        ctk.set_appearance_mode("Light")  

        self.root = ctk.CTk()
        self.camera = Camera(self.root,done=self.done)
        self.running = False



        self.backbone_name = ctk.StringVar(value="tf_mobilenetv3_small_100")  # 初期値
        self.patchcore_detection = PatchCoreDetection(self.backbone_name.get(), self.root, self)       
        self.selected_backbone = self.backbone_name.get()

        self.x_cal = 1
        

        self.conn = None
        self.s = None
        
        
        self.train_images = []
    
        self.camera_list = self.camera.camera_list
        self.btn_color_1 = "gray75"

        self.image_id = None

        self.test_image = None

        self.condition_file_path = None

        self.resize_dirty = True

        self.value_scroll = -0.5  # 初期値
        self.min_value = -1.0
        self.max_value = 0.6
        self.step = 0.01 

        self.object_count = 0

        self.last_tab_name = "検査モード"
        self.password_unlocked = False

        self.CLC_max_lines = 5000
        self.MLC_max_lines = 2500

        
        self.setting = None

        self.save_image_mode = False

        self.setup_ui()

        



    # 各フレームとモード選択画面作成
    def setup_ui(self):
           

        # PCモニターのサイズ
        screen_width = self.root.winfo_screenwidth()  # モニターの横幅
        screen_height = self.root.winfo_screenheight()  # モニターの縦幅

        self.root.geometry(f"{screen_width}x{screen_height}")
        # self.root.geometry("1920x1080")

        global main_title
        self.root.title(main_title)

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        # self.root.overrideredirect(True)

        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=0) 
        self.root.grid_rowconfigure(1, weight=1)  




        # 映像フレーム
        self.camera_frame = tk.Frame(self.root)
        self.camera_frame.grid(row=1,column=0,sticky="nsew",padx=2,pady=1) 


        # # メインタブ作成

        # CTkTabview の作成
        self.ui_tab = ctk.CTkTabview(
            master=self.root,
            width=410,      

            segmented_button_selected_color="#79FF2B",   # 選択タブの通常時の色
            segmented_button_selected_hover_color="#54B31E",  # 選択ブのホバー時の色
            segmented_button_unselected_color="#EBEBEB",   # 非選択ブの通常時の色
            segmented_button_unselected_hover_color="#CFCFCF",  # 非選択ブのホバー時の色
            text_color="black",                              # タブ内文字色
            corner_radius=6,
            fg_color="#EBEBEB",
            border_color="#9C9C9C",
            border_width=2,

            command=self.on_ui_tab_changed

        )
        self.ui_tab.grid(row=1, column=1, padx=0, pady=0, sticky="nsew")

        # タブの追加（名前付き）
        self.ui_tab.add("検査モード")
        self.ui_tab.add("デバックモード")

        # タブの中身（それぞれ Frame 的に使える）
        self.inspection_tab = self.ui_tab.tab("検査モード")
        self.debag_tab = self.ui_tab.tab("デバックモード")

        self.ui_tab._segmented_button.configure(corner_radius=6,
                                                font=("Arial", 17,"bold"),
                                                )
        for btn in self.ui_tab._segmented_button._buttons_dict.values():
            btn.configure(width=190,height=50)


        self.last_tab_index = 0
        

        self.debag_tab.grid_columnconfigure(1, weight=1) 
        self.debag_tab.grid_rowconfigure(0, weight=1)  
        self.debag_tab.grid_rowconfigure(1, weight=0,minsize=80)

        # モード選択
        self.choice_frame = tk.Frame(self.debag_tab,bg="gray")
        self.choice_frame.grid(row=0,column=0,rowspan=2,sticky="ns")

          

        # 固定機能フレーム
        self.always_frame = tk.Frame(self.debag_tab,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.always_frame.grid(row=1,column=1,sticky="nsew")
        # self.always_frame.propagate(False)

        # メイン操作フレーム
        self.main_frame = tk.Frame(self.debag_tab,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.main_frame.grid(row=0,column=1,sticky="nsew")

        
        

        

        
        # 画面分割設定
        self.division_frame = tk.Frame(self.main_frame,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.division_frame.place(x=0,y=0,relwidth=1,relheight=1)

        # カメラ設定フレーム
        self.camera_set_frame = tk.Frame(self.main_frame,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.camera_set_frame.place(x=0,y=0,relwidth=1,relheight=1)

        # 画像処理フレーム
        self.image_op_frame = tk.Frame(self.main_frame,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.image_op_frame.place(x=0,y=0,relwidth=1,relheight=1)

        # テストフレーム
        self.test_frame = tk.Frame(self.main_frame,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.test_frame.place(x=0,y=0,relwidth=1,relheight=1)

        # 学習フレーム
        self.train_frame = tk.Frame(self.main_frame,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.train_frame.place(x=0,y=0,relwidth=1,relheight=1)

        # 通信制御フレーム
        self.io_frame = tk.Frame(self.main_frame,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.io_frame.place(x=0,y=0,relwidth=1,relheight=1)


        # ??専用フレーム
        self.new_frame = tk.Frame(self.main_frame,bd=0,highlightthickness=0,bg="#EBEBEB")
        self.new_frame.place(x=0,y=0,relwidth=1,relheight=1)




        

        self.choice_frame.grid_rowconfigure(0, weight=0)  
        self.choice_frame.grid_rowconfigure(1, weight=0)  
        self.choice_frame.grid_rowconfigure(2, weight=0)  
        self.choice_frame.grid_rowconfigure(3, weight=0)
        self.choice_frame.grid_rowconfigure(4, weight=0)
        self.choice_frame.grid_rowconfigure(5, weight=0)  
        self.choice_frame.grid_rowconfigure(6, weight=1)  
        self.choice_frame.grid_rowconfigure(7, weight=0)  


        # アイコン読み込み
        self.icon_trainmode = Image.open(self.icon_path/"train_2.png")
        self.icon_testmode = Image.open(self.icon_path/"test_2.png")
        self.icon_off = Image.open(self.icon_path/"off_2.png")
        self.icon_lock = Image.open(self.icon_path / "lock.png")
        self.icon_unlock = Image.open(self.icon_path / "unlock.png")

        self.icon_camera = Image.open(self.icon_path/"camera.png")
        self.icon_study = Image.open(self.icon_path/"study.png")
        self.icon_io = Image.open(self.icon_path/"robot.png")
        


        self.icon_pic_upload = Image.open(self.icon_path/"pic_upload.png")
        self.icon_judge = Image.open(self.icon_path/"judge.png")
        self.icon_upload = Image.open(self.icon_path/"traindata.png")
        self.icon_trash = Image.open(self.icon_path/"trash.png")
        self.icon_trash_2 = Image.open(self.icon_path/"trash_2.png")
        self.icon_camera_set = Image.open(self.icon_path/"camera_set.png")
        self.icon_image_op = Image.open(self.icon_path/"image_op.png")
        self.icon_check_img = Image.open(self.icon_path/"check_img.png")
        self.icon_circlr_2 = Image.open(self.icon_path/"circlr_2.png")
        self.icon_circlr_3 = Image.open(self.icon_path/"circlr_3.png")
        self.icon_rectangle_2 = Image.open(self.icon_path/"rectangle_2.png")
        self.icon_mask = Image.open(self.icon_path/"mask.png")
        self.icon_mask_2 = Image.open(self.icon_path/"mask_2.png")
        self.icon_crop = Image.open(self.icon_path/"crop.png")
        self.icon_div_1 = Image.open(self.icon_path/"div_1.png")
        self.icon_div_2 = Image.open(self.icon_path/"div_2.png")
        self.icon_div_3 = Image.open(self.icon_path/"div_3.png")
        self.icon_div_4 = Image.open(self.icon_path/"div_4.png")
        self.icon_div_6 = Image.open(self.icon_path/"div_6.png")

        self.icon_div = Image.open(self.icon_path/"division.png")
        self.icon_start = Image.open(self.icon_path/"start.png")
        self.icon_stop = Image.open(self.icon_path/"stop.png")
        self.icon_big = Image.open(self.icon_path/"big.png")
        self.icon_small= Image.open(self.icon_path/"small.png")
        self.icon_flow= Image.open(self.icon_path/"flow.png")
        self.icon_detail= Image.open(self.icon_path/"detail.png")
        self.icon_arrow= Image.open(self.icon_path/"arrow.png")
        self.icon_center = Image.open(self.icon_path/"center.png")
        self.icon_read_all_set = Image.open(self.icon_path/"read_all_set.png")
        self.icon_write_all_set = Image.open(self.icon_path/"write_all_set.png")









        


        # アイコンリサイズ
        self.icon_trainmode_resized = self.icon_trainmode.resize((50,50))
        self.icon_testmode_resized = self.icon_testmode.resize((50,50))
        self.icon_off_resized = self.icon_off.resize((40,40))
        self.icon_lock_resized = self.icon_lock.resize((40, 40))
        self.icon_unlock_resized = self.icon_unlock.resize((40, 40))

        self.icon_camera_resized = self.icon_camera.resize((35,35))
        self.icon_study_resized = self.icon_study.resize((30,30))
        self.icon_io_resized = self.icon_io.resize((35,35))

        self.icon_pic_upload_resized = self.icon_pic_upload.resize((35,35))
        self.icon_judge_resized = self.icon_judge.resize((35,35))
        self.icon_upload_resized = self.icon_upload.resize((30,30))
        self.icon_trash_resized = self.icon_trash.resize((20,20))
        self.icon_trash_2_resized = self.icon_trash_2.resize((20,20))
        self.icon_camera_set_resized = self.icon_camera_set.resize((40,40))
        self.icon_image_op_resized = self.icon_image_op.resize((40,40))
        self.icon_check_img_resized = self.icon_check_img.resize((20,20))
        self.icon_circlr_2_resized = self.icon_circlr_2.resize((35,35))
        self.icon_circlr_3_resized = self.icon_circlr_3.resize((35,35))
        self.icon_rectangle_2_resized = self.icon_rectangle_2.resize((35,35))
        self.icon_mask_resized = self.icon_mask.resize((45,35))
        self.icon_mask_2_resized = self.icon_mask_2.resize((45,35))
        self.icon_crop_resized = self.icon_crop.resize((45,35))
        self.icon_div_1_resized = self.icon_div_1.resize((85,64))
        self.icon_div_2_resized = self.icon_div_2.resize((85,64))
        self.icon_div_3_resized = self.icon_div_3.resize((85,64))
        self.icon_div_4_resized = self.icon_div_4.resize((85,64))
        self.icon_div_6_resized = self.icon_div_6.resize((85,64))

        self.icon_div_resized = self.icon_div.resize((45,45))
        self.icon_start_resized = self.icon_start.resize((35,35))
        self.icon_stop_resized = self.icon_stop.resize((35,35))
        self.icon_big_resized = self.icon_big.resize((40,40))
        self.icon_small_resized = self.icon_small.resize((40,40))
        self.icon_flow_resized = self.icon_flow.resize((40,40))
        self.icon_detail_resized = self.icon_detail.resize((40,40))
        self.icon_arrow_resized = self.icon_arrow.resize((40,40))

        









        

        # アイコン変換
        self.icon_trainmode_tk = ctk.CTkImage(light_image=self.icon_trainmode_resized,size=(40,40))
        self.icon_testmode_tk = ctk.CTkImage(light_image=self.icon_testmode_resized,size=(40,40))
        self.icon_off_tk = ctk.CTkImage(light_image=self.icon_off_resized,size=(40,40))
        self.icon_lock_tk = ctk.CTkImage(light_image=self.icon_lock_resized, size=(40, 40))
        self.icon_unlock_tk = ctk.CTkImage(light_image=self.icon_unlock_resized, size=(40, 40))


        self.icon_camera_tk = ctk.CTkImage(light_image=self.icon_camera_resized,size=(40,40))
        self.icon_study_tk = ctk.CTkImage(light_image=self.icon_study_resized,size=(40,40))
        self.icon_io_tk = ctk.CTkImage(light_image=self.icon_io_resized,size=(40,40))

        self.icon_pic_upload_tk = ctk.CTkImage(light_image=self.icon_pic_upload_resized,size=(40,40))
        self.icon_judge_tk = ctk.CTkImage(light_image=self.icon_judge_resized,size=(40,40))
        self.icon_upload_tk = ctk.CTkImage(light_image=self.icon_upload_resized,size=(40,40))
        self.icon_trash_tk = ctk.CTkImage(light_image=self.icon_trash_resized,size=(20,20))
        self.icon_trash_2_tk = ctk.CTkImage(light_image=self.icon_trash_2_resized,size=(20,20))
        self.icon_camera_set_tk= ctk.CTkImage(light_image=self.icon_camera_set_resized,size=(35,35))
        self.icon_image_op_tk= ctk.CTkImage(light_image=self.icon_image_op_resized,size=(40,40))
        self.icon_check_img_tk= ctk.CTkImage(light_image=self.icon_check_img_resized,size=(20,20))
        self.icon_circle_2_tk= ctk.CTkImage(light_image=self.icon_circlr_2_resized,size=(35,35))
        self.icon_circle_3_tk= ctk.CTkImage(light_image=self.icon_circlr_3_resized,size=(35,35))
        self.icon_rectangle_2_tk= ctk.CTkImage(light_image=self.icon_rectangle_2_resized,size=(35,35))
        self.icon_mask_tk= ctk.CTkImage(light_image=self.icon_mask_resized,size=(54,42))
        self.icon_mask_tk_2= ctk.CTkImage(light_image=self.icon_mask_2_resized,size=(54,42))
        self.icon_crop_tk= ctk.CTkImage(light_image=self.icon_crop_resized,size=(54,42))
        self.icon_div_1_tk= ctk.CTkImage(light_image=self.icon_div_1_resized,size=(85,64))
        self.icon_div_2_tk= ctk.CTkImage(light_image=self.icon_div_2_resized,size=(85,64))
        self.icon_div_3_tk= ctk.CTkImage(light_image=self.icon_div_3_resized,size=(85,64))
        self.icon_div_4_tk= ctk.CTkImage(light_image=self.icon_div_4_resized,size=(85,64))
        self.icon_div_6_tk= ctk.CTkImage(light_image=self.icon_div_6_resized,size=(85,64))

        self.icon_div_tk= ctk.CTkImage(light_image=self.icon_div_resized,size=(40,40))
        self.icon_start_tk= ctk.CTkImage(light_image=self.icon_start_resized,size=(45,45))
        self.icon_stop_tk= ctk.CTkImage(light_image=self.icon_stop_resized,size=(45,45))
        self.icon_big_tk= ctk.CTkImage(light_image=self.icon_big_resized,size=(35,35))
        self.icon_small_tk= ctk.CTkImage(light_image=self.icon_small_resized,size=(35,35))
        self.icon_flow_tk= ctk.CTkImage(light_image=self.icon_flow_resized,size=(40,40))
        self.icon_detail_tk= ctk.CTkImage(light_image=self.icon_detail_resized,size=(50,50))
        self.icon_arrow_tk= ImageTk.PhotoImage(self.icon_arrow_resized)
        self.icon_center_tk= ctk.CTkImage(light_image=self.icon_center,size=(20,20))
        self.icon_read_all_set_tk= ctk.CTkImage(light_image=self.icon_read_all_set,size=(50,50))
        self.icon_write_all_set_tk= ctk.CTkImage(light_image=self.icon_write_all_set,size=(50,50))











        



        # モード選択ボタンのリスト
        self.mode_btn = []

        # カメラ設定モード選択ボタン
        self.btn_camera_set = ctk.CTkButton(self.choice_frame,text="カメラ設定",
                                            fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                  image=self.icon_camera_set_tk,compound="top",command=lambda:self.switch_frame(self.camera_set_frame,self.btn_camera_set))
        self.btn_camera_set.grid(row=0, column=0, sticky="new")
        self.mode_btn.append(self.btn_camera_set)
        
        # 画面分割設定選択ボタン
        self.btn_division_set = ctk.CTkButton(self.choice_frame,text="分割設定",fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                  image=self.icon_div_tk,compound="top",command=lambda:self.switch_frame(self.division_frame,self.btn_division_set))
        self.btn_division_set.grid(row=1, column=0, sticky="new")
        self.mode_btn.append(self.btn_division_set)
        
        # 学習モード選択ボタン
        self.btn_train = ctk.CTkButton(self.choice_frame,text="学習",fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                   image=self.icon_trainmode_tk,compound="top",command=lambda:self.switch_frame(self.train_frame,self.btn_train))
        self.btn_train.grid(row=2, column=0, sticky="new")
        self.mode_btn.append(self.btn_train)

        # テストモード選択ボタン
        self.btn_test = ctk.CTkButton(self.choice_frame,text="テスト",fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                  image=self.icon_testmode_tk,compound="top",command=lambda:self.switch_frame(self.test_frame,self.btn_test))
        self.btn_test.grid(row=3, column=0, sticky="new")
        self.mode_btn.append(self.btn_test)
        
        
       
        # 画像処理モード選択ボタン
        self.btn_image_op = ctk.CTkButton(self.choice_frame,text="画像処理",fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                  image=self.icon_image_op_tk,compound="top",command=lambda:self.switch_frame(self.image_op_frame,self.btn_image_op))
        self.btn_image_op.grid(row=4, column=0, sticky="new")
        self.mode_btn.append(self.btn_image_op)

        # IO通信
        self.btn_io = ctk.CTkButton(self.choice_frame,text="IO通信",fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                  image=self.icon_io_tk,compound="top",command=lambda:self.switch_frame(self.io_frame,self.btn_io))
        self.btn_io.grid(row=5, column=0, sticky="new")
        self.mode_btn.append(self.btn_io)




        # ダイカスト
        self.btn_new = ctk.CTkButton(self.choice_frame,text="new",fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                            command=lambda:self.switch_frame(self.new_frame,self.btn_new))
        # self.btn_new.grid(row=6, column=0, sticky="new")
        # self.mode_btn.append(self.btn_new)










        
      
        # 終了ボタン
        self.btn_exit = ctk.CTkButton(self.choice_frame, text="終了",fg_color="gray",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            height=60,
                                            width=80,
                                  image=self.icon_off_tk,compound="top", command=self.end)
        self.btn_exit.grid(row=7, column=0, sticky="sew",padx=2,pady=5)
        self.btn_exit_inspection = ctk.CTkButton(self.inspection_tab, text="終了",fg_color="#EBEBEB",
                                            hover_color="#A9A9A9",
                                            corner_radius=0,
                                            font=("Arial",15,"bold"),
                                            text_color="black",
                                            height=60,
                                            width=80,
                                  image=self.icon_off_tk,compound="top", command=self.end)
        self.btn_exit_inspection.place(relx=0.0, rely=1.0, anchor="sw", x=3, y=-4)

        self.btn_lock_password = ctk.CTkButton(self.inspection_tab, text="ロック中", fg_color="#EBEBEB",
                                               hover_color="#A9A9A9",
                                               corner_radius=0,
                                               font=("Arial", 15, "bold"),
                                               text_color="black",
                                               height=60,
                                               width=80,
                                               image=self.icon_lock_tk, compound="top", command=self.lock_password)
        self.btn_lock_password.place(relx=0.0, rely=1.0, anchor="sw", x=300, y=-4)





        # 条件保存＆設定ボタン設置用フレーム
        self.conditions_btn_frame = tk.Frame(self.always_frame,bg="#EBEBEB")
        self.conditions_btn_frame.grid(row=0,column=0,columnspan=2,padx=20,pady=2,sticky="ew")
        self.conditions_btn_frame.grid_columnconfigure(0,weight=1)
        self.conditions_btn_frame.grid_columnconfigure(1,weight=1)


        self.save_conditions_btn = ctk.CTkButton(self.conditions_btn_frame,text="条件保存",
                                                fg_color="#D3D3D3",
                                                hover_color="#A9A9A9",
                                                border_color="#9C9C9C",
                                                border_width=1,
                                                text_color="black",
                                                corner_radius=6,
                                                font=("Arial",15),width=120,
                                             command=self.save_conditions)
        self.save_conditions_btn.grid(row=0,column=0,padx=2,pady=5,sticky="ew")
        self.read_conditions_btn = ctk.CTkButton(self.conditions_btn_frame,text="条件読込",fg_color="#D3D3D3",
                                                hover_color="#A9A9A9",
                                                border_color="#9C9C9C",
                                                border_width=1,
                                                text_color="black",
                                                corner_radius=6,
                                                font=("Arial",15),width=120,
                                             command=self.read_conditions)
        self.read_conditions_btn.grid(row=0,column=1,padx=2,pady=5,sticky="ew")



        # カメラズーム用フレーム
        self.zoom_frame = tk.Frame(self.always_frame,bg="#EBEBEB")
        self.zoom_frame.grid(row=1,column=0,columnspan=2,padx=20,pady=3,sticky="ew")
        

        # 拡大ボタン、縮小ボタン
        self.value_btn = 1.0
        self.btn_small = ctk.CTkButton(self.zoom_frame,fg_color="#D3D3D3",text="",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",1,),
                          height=50,
                          width=50,
                          image=self.icon_small_tk,command=self.small)
        self.btn_small.pack(side="left",padx=3)
        self.btn_big = ctk.CTkButton(self.zoom_frame,fg_color="#D3D3D3",text="",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",1,),
                          height=50,
                          width=50,
                          image=self.icon_big_tk,command=self.big)
        self.btn_big.pack(side="left")


        entry_style = ttk.Style()
        entry_style.configure("Entry.TLabelframe.Label", background="#EBEBEB",font=("Arial",10,"bold"))  
        entry_style.configure("Entry.TLabelframe", background="#EBEBEB") 

        # entry設置用ラベルフレーム
        self.entry_frame = ttk.LabelFrame(self.zoom_frame,text="検査サイズ",style="Entry.TLabelframe")
        self.entry_frame.pack(side="left",padx=8,expand=True,fill="x")


        # エントリー作成_X
        self.value_x = tk.IntVar(value=700)
        vcmd =self.root.register(self.validate_input)
        self.entry_x = tk.Entry(self.entry_frame, width=6,font=("Arial",10),textvariable=self.value_x, justify="right", validate="key", validatecommand=(vcmd, "%P"),bd=5)
        self.entry_x.pack(side="left",padx=4,pady=2)

        # ×　入力
        self.X_label = tk.Label(self.entry_frame,text="X",font=("Arial",10),bg="#EBEBEB")
        self.X_label.pack(side="left")

        # エントリー作成_Y
        self.value_y = tk.IntVar(value=700)
        self.entry_y = tk.Entry(self.entry_frame, width=6,font=("Arial",10),textvariable=self.value_y, justify="right", validate="key", validatecommand=(vcmd, "%P"),bd=5)
        self.entry_y.pack(side="left",padx=4,pady=2)
           

        # バー
        self.value_touch =  tk.DoubleVar(value=0.0)
        # self.camera_bar = ttk.Scale(self.bar_frame, from_=-1.0, to=0.6, variable=self.value_touch, orient="horizontal",length=250)
        # self.camera_bar.grid(row=1,column=0,columnspan=2)

        
        # 撮影用ボタン
        self.btn_pic = ctk.CTkButton(self.always_frame,text="撮影",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),width=100,
                                       image=self.icon_camera_tk,compound="left", command=self.save_image)
        self.btn_pic.grid(row=2,column=0,padx=20,pady=5,sticky="w")


        # 解像度ラベル設置フレーム
        self.im_frame = tk.Frame(self.always_frame,bg="#EBEBEB")
        self.im_frame.grid(row=2,column=1,sticky="w")

        self.size_label = tk.Label(self.im_frame, text="解像度：カメラ未接続",font=("Arial",10,"bold"), bg="#EBEBEB")
        self.size_label.pack()
        self.always_frame.grid_columnconfigure(1,weight=1)


        self.camera_running = True
        self.thread_now_camera = threading.Thread(target=self.get_image_camera, daemon=True)

        self.entry_for_set = []


        # 実行
        self.create_camera_ui()
        self.create_division_ui()
        
        
        self.create_ui()
        self.create_inspection_ui()

        self.setting = Setting(self.root, self)
        self.setting.on_close()

        self.make_division(6,self.btn_div_6)
        self.no_1(self.div_1_mode.get())
        
        self.switch_frame(self.train_frame,self.btn_train)
        
        self.rebind_camera_frames()
        self.update_ready()

        self.camera.open_camera_default()

        self.get_size()

        # for i in (1, 2, 3, 5, 6):
        #     self.set_result_label(
        #         self.each_result_labels[i],
        #         True
        #     )

        

        self.thread_now_camera.start()

        self.updata_ui()

        
        self.root.mainloop()

    def done(self):
        if not self.camera.pipeline:
            self.end_app()
            return
        # self.camera_running = True
        # time.sleep(0.1)
        self.running = True
        self.x_cam, self.y_cam = self.camera.resolution_size  # 取得したカメラ設定の解像度
        self.size_label.config(text=f"解像度：{self.x_cam}x{self.y_cam}")
    


    def on_closing(self):
        pass

    def on_ui_tab_changed(self):
        selected_name = self.ui_tab.get()

        if selected_name == "デバックモード":
            if not self.password_unlocked:
                password = simpledialog.askstring(
                    "パスワード",
                    "このタブにアクセスするにはパスワードが必要です",
                    show="*",
                    parent=self.root
                )

                if password != "0000":
                    messagebox.showerror("エラー", "パスワードが間違っています", parent=self.root)
                    self.root.after(0, lambda: self.ui_tab.set(self.last_tab_name))
                    return

                self.password_unlocked = True
                self.btn_lock_password.configure(image=self.icon_unlock_tk, text="ロック解除中")

            self.last_tab_name = selected_name
        else:
            self.last_tab_name = selected_name



    def validate_input(self,new_value):
        if new_value == "" or new_value.isdigit():  # 空文字（削除時） or 数字のみ許可
            return True
        return False

    def update_resized_image(self, event=None):

        a = round(10 ** float(self.value_scroll), 2) # スクロールでの値を10^で変換
        b = round(10 ** float(self.value_touch.get()), 2)
        c = self.value_btn
        
        self.x_cal,self.y_cal = (round(self.x_cam * a *b *c), round(self.y_cam * a *b *c))  #　サイズ計算

    # スクロールでズームイン
    def scroll_up(self, event):
        if self.value_scroll + self.step <= self.max_value:
            self.value_scroll += self.step
        else:
            self.value_scroll = self.max_value

        self.resize_dirty = True

    # スクロールでズームアウト
    def scroll_down(self, event):
        if self.value_scroll - self.step >= self.min_value:
            self.value_scroll -= self.step
        else:
            self.value_scroll = self.min_value 

        self.resize_dirty = True

    def big(self):
        self.value_btn = self.value_btn* 1.1
        self.resize_dirty = True

    def small(self):
        self.value_btn = self.value_btn* 0.9
        self.resize_dirty = True


    # フレーム切り替え
    def switch_frame(self,frame,selected_btn):
        frame.tkraise()
        for btn in self.mode_btn:
            btn.configure(fg_color="gray",text_color="lightgray")
        selected_btn.configure(fg_color="#EBEBEB",text_color="black")



    # カメラ設定
    def create_camera_ui(self):
# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
       
        # ttkフレーム関係の設定
        style = ttk.Style()
        style.configure("Camera.TLabelframe.Label", background="#EBEBEB", font=("Arial", 11, "bold"))
        style.configure("Camera.TLabelframe", background="#EBEBEB")

        # カメラ切り替え用ラベル
        self.camera_set_label_frame = ttk.LabelFrame(self.camera_set_frame, text="カメラ変更", style="Camera.TLabelframe")
        self.camera_set_label_frame.grid(row=0, column=0, columnspan=2, pady=8, padx=20, sticky="we")

        if self.camera.cameras:

            # 各カメラのボタン作成
            for i, camera_name in enumerate(self.camera_list):
                camera_btn = ctk.CTkButton(self.camera_set_label_frame, fg_color="#D3D3D3",
                                           hover_color="#A9A9A9",
                                           border_color="#9C9C9C",
                                           border_width=1,
                                           text_color="black",
                                           corner_radius=6,
                                           text=camera_name,
                                           font=("Arial", 12, "bold"), command=lambda name=camera_name: self.change_camera(name))
                camera_btn.pack(side="top", padx=10, pady=5, expand=True, fill="x")

        else:
            self.no_camera_label = tk.Label(self.camera_set_label_frame,
                                            text="カメラが接続されていません", bg="#EBEBEB", font=("Arial", 10))
            self.no_camera_label.pack(padx=10, pady=5, expand=True)

        # スライダーの長さ
        uniform_length = 160

        self.camera_properties = ttk.LabelFrame(self.camera_set_frame, text="PROPERTIES", style="Camera.TLabelframe")
        self.camera_properties.grid(row=1, column=0, columnspan=2, pady=2, padx=20, sticky="we")

        self.camera_set_frame.grid_columnconfigure(0, weight=1)

        # 明るさ設定ラベル
        self.brightness_label = tk.Label(self.camera_properties, text="● Exposure",
                                         bg="#EBEBEB", font=("Arial", 11, "bold"))
        self.brightness_label.grid(row=2, column=0, columnspan=2, pady=2, padx=10, sticky="w")
        # 明るさ設定フレーム
        self.brightness_frame = tk.Frame(self.camera_properties, bg="#EBEBEB")
        self.brightness_frame.grid(row=3, column=0, columnspan=2, padx=10, pady=5, sticky="w")

        self.gain_var = tk.DoubleVar(value=self.camera.gain)
        self.exp_var = tk.IntVar(value=self.camera.exposure_time)

        self.create_slider_with_entry(self.brightness_frame, "Gain", self.gain_var, 0, 48, uniform_length)
        self.create_slider_with_entry(self.brightness_frame, "Exposure Time", self.exp_var, 100, 150000, uniform_length)

        # 調整用空白
        self._label = tk.Label(self.camera_properties, text="", bg="#EBEBEB", font=("Arial", 5, "bold"))
        self._label.grid(row=4, column=0, columnspan=2, pady=3)

        # カラー調整ラベル
        self.color_label = tk.Label(self.camera_properties, text="● Color", bg="#EBEBEB", font=("Arial", 11, "bold"))
        self.color_label.grid(row=5, column=0, columnspan=2, pady=2, padx=10, sticky="w")

        # カラー設定
        self.color_frame = tk.Frame(self.camera_properties, bg="#EBEBEB")
        self.color_frame.grid(row=6, column=0, columnspan=2, padx=10, pady=5, sticky="w")

        self.red_var = tk.DoubleVar(value=self.camera.white_balance_red)
        self.blue_var = tk.DoubleVar(value=self.camera.white_balance_blue)
        self.green_var = tk.DoubleVar(value=self.camera.white_balance_green)

        self.create_slider_with_entry(self.color_frame, "Red", self.red_var, 0.0, 3.98, uniform_length)
        self.create_slider_with_entry(self.color_frame, "Blue", self.blue_var, 0.0, 3.98, uniform_length)
        self.create_slider_with_entry(self.color_frame, "Green", self.green_var, 0.0, 3.98, uniform_length)

    def change_camera(self, name):
        self.running = False
        # カメラ画像取得の別スレッドの制御
        self.camera_running = False

        self.camera.set_camera_name(name)

        self.camera.get_resolutions(name)

        self.camera.camera_choice.deiconify()
        

    def apply_camera_settings(self):
        
        if self.camera.cameras and self.running:

            # スライダーとエントリーの値を反映
            self.camera.Tis.Set_Property("Gain", self.gain_var.get())
            self.camera.Tis.Set_Property("ExposureTime", self.exp_var.get())
            if not self.camera.is_monochrome:
                self.camera.Tis.Set_Property("BalanceWhiteRed", self.red_var.get())
                self.camera.Tis.Set_Property("BalanceWhiteBlue", self.blue_var.get())
                self.camera.Tis.Set_Property("BalanceWhiteGreen", self.green_var.get())


    def create_slider_with_entry(self, parent, label, var, min_val, max_val, length):
        # Frame/Label を CTk に
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", pady=3, expand=True)

        ctk.CTkLabel(frame, text=label, width=15, anchor="w").grid(row=0, column=0, sticky="nw")

        # スライダー（CTkSliderはvariable=が無い → commandでvarを更新）
        def on_slider(value):
            var.set(float(value))
            entry.delete(0, tk.END)
            entry.insert(0, f"{var.get():.2f}")
            self.apply_camera_settings()

        slider = ctk.CTkSlider(frame, from_=min_val, to=max_val, command=on_slider)
        slider.grid(row=1, column=0, sticky="nw", pady=5)
        slider.configure(width=max(int(length), 1))  # 長さ（0防止）
        slider.set(var.get())  # 初期位置

        # Entry（CTkEntryに）
        entry = ctk.CTkEntry(frame, width=70, justify="right")
        self.entry_for_set.append(entry)
        entry.grid(row=1, column=2, sticky="nw", padx=10)
        entry.insert(0, str(var.get()))

        # Entry → スライダー（Enterで反映）
        def update_scale(event=None):
            try:
                value = float(entry.get())
                if min_val <= value <= max_val:
                    var.set(value)
                    slider.set(value)
                    self.apply_camera_settings()
            except ValueError:
                pass

        entry.bind("<Return>", update_scale)


# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊

    def create_division_ui(self):

        if self.camera.cameras:
            self.div_1_mode = ctk.StringVar(value="検査画像")  # 初期値
        else:
            self.div_1_mode = ctk.StringVar(value="判定画像")  # 初期値
        self.selected_div_1_mode = self.div_1_mode.get()

        self.div_2_mode = ctk.StringVar(value="判定画像")  # 初期値
        self.selected_div_2_mode = self.div_2_mode.get()
        self.div_3_mode = ctk.StringVar(value="判定画像")  # 初期値
        self.selected_div_3_mode = self.div_3_mode.get()
        self.div_4_mode = ctk.StringVar(value="カメラ映像")  # 初期値
        self.selected_div_4_mode = self.div_4_mode.get()

        self.div_5_mode = ctk.StringVar(value="判定画像")  # 初期値
        self.selected_div_5_mode = self.div_5_mode.get()

        self.div_6_mode = ctk.StringVar(value="判定画像")  # 初期値
        self.selected_div_6_mode = self.div_6_mode.get()




        # ttkフレーム関係の設定
        style = ttk.Style()
        style.configure("division_frame.TLabelframe.Label", background="#EBEBEB",font=("Arial",11,"bold"))  
        style.configure("division_frame.TLabelframe", background="#EBEBEB") 

        self.division_frame.grid_columnconfigure(0, weight=1)

        # 分割替え用ラベル
        self.division_choice_frame = ttk.LabelFrame(self.division_frame,text="画面分割設定",style="division_frame.TLabelframe")
        self.division_choice_frame.grid(row=0, column=0,pady=8, padx=20, sticky="we")

        self.btn_div_1 = ctk.CTkButton(self.division_choice_frame,hover_color="#A9A9A9",fg_color="#f0f0f0",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),text="",width=90,
                                       image=self.icon_div_1_tk, command=lambda n=1:self.make_division(n,self.btn_div_1))
        self.btn_div_1.grid(row=0,column=0,padx=5,pady=5)

        self.btn_div_2 = ctk.CTkButton(self.division_choice_frame,hover_color="#A9A9A9",fg_color="#D3D3D3",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),text="",width=70,
                                       image=self.icon_div_2_tk, command=lambda n=2:self.make_division(n,self.btn_div_2))
        self.btn_div_2.grid(row=0,column=1,padx=5,pady=5)

        self.btn_div_3 = ctk.CTkButton(self.division_choice_frame,hover_color="#A9A9A9",fg_color="#D3D3D3",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),text="",width=70,
                                       image=self.icon_div_3_tk, command=lambda n=3:self.make_division(n,self.btn_div_3))
        self.btn_div_3.grid(row=1,column=0,padx=5,pady=5)

        self.btn_div_4 = ctk.CTkButton(self.division_choice_frame,hover_color="#A9A9A9",fg_color="#D3D3D3",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),text="",width=70,
                                       image=self.icon_div_4_tk, command=lambda n=4:self.make_division(n,self.btn_div_4))
        self.btn_div_4.grid(row=1,column=1,padx=5,pady=5)

        self.btn_div_6 = ctk.CTkButton(self.division_choice_frame,hover_color="#A9A9A9",fg_color="#D3D3D3",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),text="",width=70,
                                       image=self.icon_div_6_tk, command=lambda n=6:self.make_division(n,self.btn_div_6))
        self.btn_div_6.grid(row=2,column=0,columnspan=2,padx=5,pady=5)

        self.division_choice_frame.grid_rowconfigure(0, weight=1)
        self.division_choice_frame.grid_rowconfigure(1, weight=1)
        self.division_choice_frame.grid_rowconfigure(2, weight=1)

        self.division_choice_frame.grid_columnconfigure(0, weight=1)
        self.division_choice_frame.grid_columnconfigure(1, weight=1)
        
        


        # 画面設定用ラベル
        self.division_image_frame = ttk.LabelFrame(self.division_frame,text="各画面設定",style="division_frame.TLabelframe")
        self.division_image_frame.grid(row=1, column=0,pady=8, padx=20, sticky="we")
        self.division_image_frame.grid_columnconfigure(1, weight=1)


        self.image_frame_1_label = tk.Label(self.division_image_frame,text="画面No.1",bg="#EBEBEB")
        self.image_frame_1_label.grid(row=0,column=0,padx=5)
        self.image_frame_2_label = tk.Label(self.division_image_frame,text="画面No.2",bg="#EBEBEB")
        self.image_frame_2_label.grid(row=2,column=0,padx=5)
        self.image_frame_3_label = tk.Label(self.division_image_frame,text="画面No.3",bg="#EBEBEB")
        self.image_frame_3_label.grid(row=4,column=0,padx=5)
        self.image_frame_4_label = tk.Label(self.division_image_frame,text="画面No.4",bg="#EBEBEB")
        self.image_frame_4_label.grid(row=6,column=0,padx=5)
        self.image_frame_5_label = tk.Label(self.division_image_frame,text="画面No.5",bg="#EBEBEB")
        self.image_frame_5_label.grid(row=8,column=0,padx=5)
        self.image_frame_6_label = tk.Label(self.division_image_frame,text="画面No.6",bg="#EBEBEB")
        self.image_frame_6_label.grid(row=10,column=0,padx=5)

        self.space_label_1 = tk.Label(self.division_image_frame,text="",bg="#EBEBEB")
        self.space_label_1.grid(row=1,column=0,columnspan=2)
        self.space_label_2 = tk.Label(self.division_image_frame,text="",bg="#EBEBEB")
        self.space_label_2.grid(row=3,column=0,columnspan=2)
        self.space_label_3 = tk.Label(self.division_image_frame,text="",bg="#EBEBEB")
        self.space_label_3.grid(row=5,column=0,columnspan=2)
        self.space_label_4 = tk.Label(self.division_image_frame,text="",bg="#EBEBEB")
        self.space_label_4.grid(row=7,column=0,columnspan=2)
        self.space_label_5 = tk.Label(self.division_image_frame,text="",bg="#EBEBEB")
        self.space_label_5.grid(row=9,column=0,columnspan=2)
        


        # 画面内容設定用
        self.div_1_dropdown = ctk.CTkComboBox(self.division_image_frame, values=["カメラ映像", "判定画像","検査用画像"], 
                                           variable=self.div_1_mode, state="readonly",command=self.no_1,)
        self.div_1_dropdown.grid(row=0,column=1,padx=5,pady=3,sticky="ew")
        self.div_2_dropdown = ctk.CTkComboBox(self.division_image_frame, values=["","カメラ映像", "判定画像","検査用画像"], 
                                           variable=self.div_2_mode, state="readonly",command=self.no_2,)
        self.div_2_dropdown.grid(row=2,column=1,padx=5,pady=3,sticky="ew")
        self.div_3_dropdown = ctk.CTkComboBox(self.division_image_frame, values=["","カメラ映像", "判定画像","検査用画像"], 
                                           variable=self.div_3_mode, state="readonly",command=self.no_3)
        self.div_3_dropdown.grid(row=4,column=1,padx=5,pady=3,sticky="ew")
        self.div_4_dropdown = ctk.CTkComboBox(self.division_image_frame, values=["","カメラ映像", "判定画像","検査用画像"], 
                                           variable=self.div_4_mode, state="readonly",command=self.no_4)
        self.div_4_dropdown.grid(row=6,column=1,padx=5,pady=3,sticky="ew")
        self.div_5_dropdown = ctk.CTkComboBox(self.division_image_frame, values=["","カメラ映像", "判定画像","検査用画像"], 
                                           variable=self.div_5_mode, state="readonly",command=self.no_5)
        self.div_5_dropdown.grid(row=8,column=1,padx=5,pady=3,sticky="ew")
        self.div_6_dropdown = ctk.CTkComboBox(self.division_image_frame, values=["","カメラ映像", "判定画像","検査用画像"], 
                                           variable=self.div_6_mode, state="readonly",command=self.no_6)
        self.div_6_dropdown.grid(row=10,column=1,padx=5,pady=3,sticky="ew")


        # 分割画面フレーム作成
        self.frame_1 = tk.Frame(self.camera_frame,relief="groove",bd=2)
        self.frame_2 = tk.Frame(self.camera_frame,relief="groove",bd=2)
        self.frame_3 = tk.Frame(self.camera_frame,relief="groove",bd=2)
        self.frame_4 = tk.Frame(self.camera_frame,relief="groove",bd=2)
        self.frame_5 = tk.Frame(self.camera_frame,relief="groove",bd=2)
        self.frame_6 = tk.Frame(self.camera_frame,relief="groove",bd=2)


        

        self.frame_1.grid(row=0,column=0,sticky="nsew")
        self.camera_frame.grid_rowconfigure(0, weight=1)
        self.camera_frame.grid_columnconfigure(0, weight=1)
        
        

        self.canvas_1 = tk.Canvas(self.frame_1,width=10000,height=10000,bg="black",bd=0,highlightthickness=0) 
        self.canvas_1.grid(row=0,column=0,sticky="nsew")
        self.frame_1.grid_rowconfigure(0, weight=1)
        self.frame_1.grid_columnconfigure(0, weight=1)
        
        self.test_canvases = [] # 初期値
        

        self.canvas_2 = tk.Canvas(self.frame_2,width=10000,height=10000,bg="black",bd=0,highlightthickness=0) 
        self.canvas_2.grid(row=0,column=0,sticky="nsew")
        self.frame_2.grid_rowconfigure(0, weight=1)
        self.frame_2.grid_columnconfigure(0, weight=1)
        
        
        self.canvas_3 = tk.Canvas(self.frame_3,width=10000,height=10000,bg="black",bd=0,highlightthickness=0) 
        self.canvas_3.grid(row=0,column=0,sticky="nsew")
        self.frame_3.grid_rowconfigure(0, weight=1)
        self.frame_3.grid_columnconfigure(0, weight=1)


        self.canvas_4 = tk.Canvas(self.frame_4,width=10000,height=10000,bg="black",bd=0,highlightthickness=0) 
        self.canvas_4.grid(row=0,column=0,sticky="nsew")
        self.frame_4.grid_rowconfigure(0, weight=1)
        self.frame_4.grid_columnconfigure(0, weight=1)


        self.canvas_5 = tk.Canvas(self.frame_5,width=10000,height=10000,bg="black",bd=0,highlightthickness=0) 
        self.canvas_5.grid(row=0,column=0,sticky="nsew")
        self.frame_5.grid_rowconfigure(0, weight=1)
        self.frame_5.grid_columnconfigure(0, weight=1)


        self.canvas_6 = tk.Canvas(self.frame_6,width=10000,height=10000,bg="black",bd=0,highlightthickness=0) 
        self.canvas_6.grid(row=0,column=0,sticky="nsew")
        self.frame_6.grid_rowconfigure(0, weight=1)
        self.frame_6.grid_columnconfigure(0, weight=1)


        self.result_canvases = [self.canvas_1,self.canvas_2,self.canvas_3,self.canvas_4,self.canvas_5,self.canvas_6] # 初期値
        self.result_canvases_2 = [self.canvas_2] # 初期値
        self.result_canvases_3 = [self.canvas_3] # 初期値

        self.camera_canvases = [self.canvas_4] # 初期値
        self.camera_frames = [self.frame_4] # 初期値

        self.result_canvases_5 = [self.canvas_5] # 初期値
        self.result_canvases_6 = [self.canvas_6] # 初期値

        self.all_canvases_order = [
                self.canvas_1,
                self.canvas_2,
                self.canvas_3,
                self.canvas_4,
                self.canvas_5,
                self.canvas_6,
            ]


        # フレームラベル付用フレーム
        self.each_label_1_frame = tk.Frame(self.frame_1,bg="black",bd=0,highlightthickness=0)
        self.each_label_1_frame.place(x=3,y=3)
        self.each_label_2_frame = tk.Frame(self.frame_2,bg="black",bd=0,highlightthickness=0)
        self.each_label_2_frame.place(x=3,y=3)
        self.each_label_3_frame = tk.Frame(self.frame_3,bg="black",bd=0,highlightthickness=0)
        self.each_label_3_frame.place(x=3,y=3)
        self.each_label_4_frame = tk.Frame(self.frame_4,bg="black",bd=0,highlightthickness=0)
        self.each_label_4_frame.place(x=3,y=3)
        self.each_label_5_frame = tk.Frame(self.frame_5,bg="black",bd=0,highlightthickness=0)
        self.each_label_5_frame.place(x=3,y=3)
        self.each_label_6_frame = tk.Frame(self.frame_6,bg="black",bd=0,highlightthickness=0)
        self.each_label_6_frame.place(x=3,y=3)




        # フレームラベル付
        self.frame_1_label = tk.Label(self.each_label_1_frame,text="判定画像",bg="black",fg="white",font=("Arial",13,"bold"))
        self.frame_1_label.grid(row=0,column=0)
        self.frame_2_label = tk.Label(self.each_label_2_frame,text="判定画像",bg="black",fg="white",font=("Arial",13,"bold"))
        self.frame_2_label.grid(row=0,column=0)
        self.frame_3_label = tk.Label(self.each_label_3_frame,text="判定画像",bg="black",fg="white",font=("Arial",13,"bold"))
        self.frame_3_label.grid(row=0,column=0)
        self.frame_4_label = tk.Label(self.each_label_4_frame,text="カメラ映像",bg="black",fg="white",font=("Arial",13,"bold"))
        self.frame_4_label.grid(row=0,column=0)
        self.frame_5_label = tk.Label(self.each_label_5_frame,text="判定画像",bg="black",fg="white",font=("Arial",13,"bold"))
        self.frame_5_label.grid(row=0,column=0)
        self.frame_6_label = tk.Label(self.each_label_6_frame,text="判定画像",bg="black",fg="white",font=("Arial",13,"bold"))
        self.frame_6_label.grid(row=0,column=0)

        self.each_result_labels = [None] * 7
        self.each_result_labels[1] = tk.Label(self.each_label_1_frame,text="",
                                                    bg="black",
                                                    fg="white",
                                                    font=("Arial", 13,"bold"),
                                                    )
        
        self.each_result_labels[2] = tk.Label(self.each_label_2_frame,text="",
                                                    bg="black",
                                                    fg="white",
                                                    font=("Arial", 13,"bold"),
                                                    )
        self.each_result_labels[3] = tk.Label(self.each_label_3_frame,text="",
                                                    bg="black",
                                                    fg="white",
                                                    font=("Arial", 13,"bold"),
                                                    )
        self.each_result_labels[4] = tk.Label(self.each_label_4_frame,text="",
                                                    bg="black",
                                                    fg="white",
                                                    font=("Arial", 13,"bold"),
                                                    )
        self.each_result_labels[5] = tk.Label(self.each_label_5_frame,text="",
                                                    bg="black",
                                                    fg="white",
                                                    font=("Arial", 13,"bold"),
                                                    )
        self.each_result_labels[6] = tk.Label(self.each_label_6_frame,text="",
                                                    bg="black",
                                                    fg="white",
                                                    font=("Arial", 13,"bold"),
                                                    )
        







        self.center_btn_1 = ctk.CTkButton(self.each_label_1_frame,text="",bg_color="black",fg_color="black",
                          hover_color="chartreuse1",
                          border_color="white",
                          border_width=1,
                          corner_radius=6,width=10,height=10,
                          image=self.icon_center_tk, command=lambda: self.ceter_line_switch(self.center_btn_1))
        

        self.center_btn_2 = ctk.CTkButton(self.each_label_2_frame,text="",bg_color="black",fg_color="black",
                          hover_color="chartreuse1",
                          border_color="white",
                          border_width=1,
                          corner_radius=6,width=10,height=10,
                          image=self.icon_center_tk, command=lambda: self.ceter_line_switch(self.center_btn_2))
        self.center_btn_3 = ctk.CTkButton(self.each_label_3_frame,text="",bg_color="black",fg_color="black",
                          hover_color="chartreuse1",
                          border_color="white",
                          border_width=1,
                          corner_radius=6,width=10,height=10,
                          image=self.icon_center_tk, command=lambda: self.ceter_line_switch(self.center_btn_3))
        self.center_btn_4 = ctk.CTkButton(self.each_label_4_frame,text="",bg_color="black",fg_color="black",
                          hover_color="chartreuse1",
                          border_color="white",
                          border_width=1,
                          corner_radius=6,width=10,height=10,
                          image=self.icon_center_tk, command=lambda: self.ceter_line_switch(self.center_btn_4))

        self.set_center_btn(self.center_btn_4,True)
        self.center_switch = False

        self.center_btn_5 = ctk.CTkButton(self.each_label_5_frame,text="",bg_color="black",fg_color="black",
                          hover_color="chartreuse1",
                          border_color="white",
                          border_width=1,
                          corner_radius=6,width=10,height=10,
                          image=self.icon_center_tk, command=lambda: self.ceter_line_switch(self.center_btn_5))
        self.center_btn_6 = ctk.CTkButton(self.each_label_6_frame,text="",bg_color="black",fg_color="black",
                          hover_color="chartreuse1",
                          border_color="white",
                          border_width=1,
                          corner_radius=6,width=10,height=10,
                          image=self.icon_center_tk, command=lambda: self.ceter_line_switch(self.center_btn_6))



        self.div_number = "1"

       
        self.canvases_2 = [self.canvas_1,self.canvas_2]
        self.canvases_3 = [self.canvas_1,self.canvas_2]
        self.canvases_4 = [self.canvas_1,self.canvas_2,self.canvas_3,self.canvas_4]




    def make_division(self, n, btn):
        self.btn_div_1.configure(fg_color="#f0f0f0",)
        self.btn_div_2.configure(fg_color="#f0f0f0",)
        self.btn_div_3.configure(fg_color="#f0f0f0",)
        self.btn_div_4.configure(fg_color="#f0f0f0",)
        self.btn_div_6.configure(fg_color="#f0f0f0",)

        btn.configure(fg_color="chartreuse1")

        # 分割フレーム全非表示
        for widget in self.camera_frame.winfo_children():
            widget.grid_forget()

        # 使用するフレームとキャンバスをリストで管理
        self.canvases = []

        self.div_number = f"{n}"

        if n == 6:
            for r in range(6):
                self.camera_frame.grid_rowconfigure(r, weight=0, uniform="")
            for c in range(6):
                self.camera_frame.grid_columnconfigure(c, weight=0, uniform="")

        if n == 1:
            self.div_number = "1"
            # self._reset_camera_frame_grid(rows=1, cols=1)
            self.frame_1.grid(row=0, column=0, sticky="nsew")
            self.camera_frame.grid_rowconfigure(0, weight=1)
            self.camera_frame.grid_columnconfigure(0, weight=1)
            self.no_1(self.div_1_mode.get())
            self.canvases.append(self.canvas_1)

        elif n == 2:
            self.div_number = "2"
            # self._reset_camera_frame_grid(rows=2, cols=1)
            self.frame_1.grid(row=0, column=0, sticky="nsew")
            self.frame_2.grid(row=1, column=0, sticky="nsew")

            self.camera_frame.grid_rowconfigure(0, weight=1)
            self.camera_frame.grid_rowconfigure(1, weight=1)
            self.camera_frame.grid_columnconfigure(0, weight=1)
            self.no_1(self.div_1_mode.get())
            self.no_2(self.div_2_mode.get())
            self.canvases.extend([self.canvas_1, self.canvas_2])

        elif n == 3:
            self.div_number = "3"
            # self._reset_camera_frame_grid(rows=1, cols=2)
            self.frame_1.grid(row=0, column=0, sticky="nsew")
            self.frame_2.grid(row=0, column=1, sticky="nsew")

            self.camera_frame.grid_rowconfigure(0, weight=1)
            self.camera_frame.grid_columnconfigure(0, weight=1)
            self.camera_frame.grid_columnconfigure(1, weight=1)
            self.no_1(self.div_1_mode.get())
            self.no_2(self.div_2_mode.get())
            self.canvases.extend([self.canvas_1, self.canvas_2])

        elif n == 4:
            self.div_number = "4"
            # self._reset_camera_frame_grid(rows=2, cols=2)
            self.frame_1.grid(row=0, column=0, sticky="nsew")
            self.frame_2.grid(row=0, column=1, sticky="nsew")
            self.frame_3.grid(row=1, column=0, sticky="nsew")
            self.frame_4.grid(row=1, column=1, sticky="nsew")

            self.camera_frame.grid_rowconfigure(0, weight=1)
            self.camera_frame.grid_rowconfigure(1, weight=1)
            self.camera_frame.grid_columnconfigure(0, weight=1)
            self.camera_frame.grid_columnconfigure(1, weight=1)
            self.no_1(self.div_1_mode.get())
            self.no_2(self.div_2_mode.get())
            self.no_3(self.div_3_mode.get())
            self.no_4(self.div_4_mode.get())
            self.canvases.extend([self.canvas_1, self.canvas_2, self.canvas_3, self.canvas_4])


        elif n == 6:
            self.div_number = "6"
            # self._reset_camera_frame_grid(rows=2, cols=2)
            self.frame_1.grid(row=0, column=0, sticky="nsew")
            self.frame_2.grid(row=0, column=1, sticky="nsew")
            self.frame_3.grid(row=0, column=2, sticky="nsew")
            self.frame_4.grid(row=1, column=0, sticky="nsew")
            self.frame_5.grid(row=1, column=1, sticky="nsew")
            self.frame_6.grid(row=1, column=2, sticky="nsew")


            self.camera_frame.grid_rowconfigure(0, weight=1)
            self.camera_frame.grid_rowconfigure(1, weight=1)
            self.camera_frame.grid_columnconfigure(0, weight=1)
            self.camera_frame.grid_columnconfigure(1, weight=1)
            self.camera_frame.grid_columnconfigure(2, weight=1)
            self.no_1(self.div_1_mode.get())
            self.no_2(self.div_2_mode.get())
            self.no_3(self.div_3_mode.get())
            self.no_4(self.div_4_mode.get())
            self.no_5(self.div_5_mode.get())
            self.no_6(self.div_6_mode.get())


            self.canvases.extend([self.canvas_1, self.canvas_2, self.canvas_3, self.canvas_4, self.canvas_5, self.canvas_6])





        self.root.update_idletasks()
        # 各キャンバスをリサイズし直し、中央に配置
        self.update_canvas_layout()



    def update_canvas_layout(self):
        for canvas in self.canvases:
            canvas.delete("all")
            self.image_ids = {}
            self.result_ids = {}
            self.test_ids = {}
            canvas.grid_forget()  # いったん削除
            canvas.grid(row=0, column=0, sticky="nsew")  # フレーム中央に配置

            parent_frame = canvas.master
            parent_frame.grid_rowconfigure(0, weight=1)
            parent_frame.grid_columnconfigure(0, weight=1)
        
    def set_result_label(self,label,show):
        if show: 
            label.grid(row=0,column=1) #表示
        else:
            label.grid_remove() #非表示

    def set_center_btn(self,btn,show):
        if show: 
            btn.grid(row=0,column=1) #表示
        else:
            btn.grid_remove() #非表示 

        


    def no_1(self,value: str):
        # self.selected_div_1_mode = self.div_1_mode.get()
        self.selected_div_1_mode = value
        if self.selected_div_1_mode == "カメラ映像":
            self.frame_1_label.config(text="カメラ映像")
            self.set_center_btn(self.center_btn_1,True)
            self.set_result_label(self.each_result_labels[1],False)
            
            if self.canvas_1 not in self.camera_canvases:
                self.camera_canvases.append(self.canvas_1)
            if self.frame_1 not in self.camera_frames:
                self.camera_frames.append(self.frame_1)
            if self.canvas_1 in self.result_canvases:
                self.result_canvases.remove(self.canvas_1)
            if self.canvas_1 in self.test_canvases:
                self.test_canvases.remove(self.canvas_1)

        elif self.selected_div_1_mode == "判定画像":
            self.frame_1_label.config(
                text=self.setting.inspection_name_vars[0].get()
            )
            self.set_center_btn(self.center_btn_1,False)
            self.set_result_label(self.each_result_labels[1],True)
            if self.canvas_1 not in self.result_canvases:
                self.result_canvases.append(self.canvas_1)
            if self.canvas_1 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_1)
            if self.canvas_1 in self.camera_frames:
                self.camera_frames.remove(self.canvas_1)
            if self.canvas_1 in self.test_canvases:
                self.test_canvases.remove(self.canvas_1)

        elif self.selected_div_1_mode == "検査用画像":
            self.frame_1_label.config(text="検査用画像")
            self.set_center_btn(self.center_btn_1,False)
            self.set_result_label(self.each_result_labels[1],False)
            
            if self.canvas_1 not in self.test_canvases:
                self.test_canvases.append(self.canvas_1)
            if self.canvas_1 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_1)
            if self.canvas_1 in self.camera_frames:
                self.camera_frames.remove(self.canvas_1)
            if self.canvas_1 in self.result_canvases:
                self.result_canvases.remove(self.canvas_1)


        self.image_ids = {}
        self.update_ready()
        self.rebind_camera_frames()
        
    def ceter_line_switch(self,btn=None):
        self.center_switch = not self.center_switch
        if self.center_switch:
            self.center_btn_1.configure(fg_color="chartreuse1")
            self.center_btn_2.configure(fg_color="chartreuse1")
            self.center_btn_3.configure(fg_color="chartreuse1")
            self.center_btn_4.configure(fg_color="chartreuse1")
            self.center_btn_5.configure(fg_color="chartreuse1")
            self.center_btn_6.configure(fg_color="chartreuse1")

        else:
            self.center_btn_1.configure(fg_color="black")
            self.center_btn_2.configure(fg_color="black")
            self.center_btn_3.configure(fg_color="black")
            self.center_btn_4.configure(fg_color="black")
            self.center_btn_5.configure(fg_color="black")
            self.center_btn_6.configure(fg_color="black")


  

    
    def no_2(self,value: str):
        # self.selected_div_2_mode = self.div_2_mode.get()
        self.selected_div_2_mode = value
        if self.selected_div_2_mode == "カメラ映像":
            self.frame_2_label.config(text="カメラ映像")
            self.set_center_btn(self.center_btn_2,True)
            self.set_result_label(self.each_result_labels[2],False)
            
            if self.canvas_2 not in self.camera_canvases:
                self.camera_canvases.append(self.canvas_2)
            if self.frame_2 not in self.camera_frames:
                self.camera_frames.append(self.frame_2)
            if self.canvas_2 in self.result_canvases:
                self.result_canvases.remove(self.canvas_2)
            if self.canvas_2 in self.test_canvases:
                self.test_canvases.remove(self.canvas_2)

        elif self.selected_div_2_mode == "判定画像":
            self.frame_2_label.config(
                text=self.setting.inspection_name_vars[1].get()
            )
            self.set_center_btn(self.center_btn_2,False)
            self.set_result_label(self.each_result_labels[2],True)
            if self.canvas_2 not in self.result_canvases:
                self.result_canvases.append(self.canvas_2)
            if self.canvas_2 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_2)
            if self.canvas_2 in self.camera_frames:
                self.camera_frames.remove(self.canvas_2)
            if self.canvas_2 in self.test_canvases:
                self.test_canvases.remove(self.canvas_2)

        elif self.selected_div_2_mode == "検査用画像":
            self.frame_2_label.config(text="検査用画像")
            self.set_center_btn(self.center_btn_2,False)
            self.set_result_label(self.each_result_labels[2],False)
  
            if self.canvas_2 not in self.test_canvases:
                self.test_canvases.append(self.canvas_2)
            if self.canvas_2 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_2)
            if self.canvas_2 in self.camera_frames:
                self.camera_frames.remove(self.canvas_2)
            if self.canvas_2 in self.result_canvases:
                self.result_canvases.remove(self.canvas_2)

        elif self.selected_div_2_mode == "":
            self.frame_2_label.config(text="指定なし")
            self.set_center_btn(self.center_btn_2,False)
            self.set_result_label(self.each_result_labels[2],False)
       
            if self.canvas_2 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_2)
            if self.canvas_2 in self.camera_frames:
                self.camera_frames.remove(self.canvas_2)
            if self.canvas_2 in self.result_canvases:
                self.result_canvases.remove(self.canvas_2)
            if self.canvas_2 in self.test_canvases:
                self.test_canvases.remove(self.canvas_2)


        self.image_ids = {}
        self.update_ready()
        self.rebind_camera_frames()



    def no_3(self,value: str):
        # self.selected_div_3_mode = self.div_3_mode.get()
        self.selected_div_3_mode = value
        if self.selected_div_3_mode == "カメラ映像":
            self.frame_3_label.config(text="カメラ映像")
            self.set_center_btn(self.center_btn_3,True)
            self.set_result_label(self.each_result_labels[3],False)
     
            if self.canvas_3 not in self.camera_canvases:
                self.camera_canvases.append(self.canvas_3)
            if self.frame_3 not in self.camera_frames:
                self.camera_frames.append(self.frame_3)
            if self.canvas_3 in self.result_canvases:
                self.result_canvases.remove(self.canvas_3)
            if self.canvas_3 in self.test_canvases:
                self.test_canvases.remove(self.canvas_3)

        elif self.selected_div_3_mode == "判定画像":
            self.frame_3_label.config(
                text=self.setting.inspection_name_vars[2].get()
            )
            self.set_center_btn(self.center_btn_3,False)
            self.set_result_label(self.each_result_labels[3],True)
            if self.canvas_3 not in self.result_canvases:
                self.result_canvases_3.append(self.canvas_3)
            if self.canvas_3 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_3)
            if self.canvas_3 in self.camera_frames:
                self.camera_frames.remove(self.canvas_3)
            if self.canvas_3 in self.test_canvases:
                self.test_canvases.remove(self.canvas_3)

        elif self.selected_div_3_mode == "検査用画像":
            self.frame_3_label.config(text="検査用画像")
            self.set_center_btn(self.center_btn_3,False)
            self.set_result_label(self.each_result_labels[3],False)
           
            if self.canvas_3 not in self.test_canvases:
                self.test_canvases.append(self.canvas_3)
            if self.canvas_3 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_3)
            if self.canvas_3 in self.camera_frames:
                self.camera_frames.remove(self.canvas_3)
            if self.canvas_3 in self.result_canvases:
                self.result_canvases.remove(self.canvas_3)

        elif self.selected_div_3_mode == "":
            self.frame_3_label.config(text="指定なし")
            self.set_center_btn(self.center_btn_3,False)
            self.set_result_label(self.each_result_labels[3],False)
           
            if self.canvas_3 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_3)
            if self.canvas_3 in self.camera_frames:
                self.camera_frames.remove(self.canvas_3)
            if self.canvas_3 in self.result_canvases:
                self.result_canvases.remove(self.canvas_3)
            if self.canvas_3 in self.test_canvases:
                self.test_canvases.remove(self.canvas_3)


        self.image_ids = {}
        self.update_ready()
        self.rebind_camera_frames()


    def no_4(self,value: str):
        # self.selected_div_4_mode = self.div_4_mode.get()
        self.selected_div_4_mode = value
        if self.selected_div_4_mode == "カメラ映像":
            self.frame_4_label.config(text="カメラ映像")
            self.set_center_btn(self.center_btn_4,True)
            self.set_result_label(self.each_result_labels[4],False)
           
            if self.canvas_4 not in self.camera_canvases:
                self.camera_canvases.append(self.canvas_4)
            if self.frame_4 not in self.camera_frames:
                self.camera_frames.append(self.frame_4)
            if self.canvas_4 in self.result_canvases:
                self.result_canvases.remove(self.canvas_4)
            if self.canvas_4 in self.test_canvases:
                self.test_canvases.remove(self.canvas_4)

        elif self.selected_div_4_mode == "判定画像":
            self.frame_4_label.config(text="判定画像")
            self.set_center_btn(self.center_btn_4,False)
            self.set_result_label(self.each_result_labels[4],True)
            if self.canvas_4 not in self.result_canvases:
                self.result_canvases.append(self.canvas_4)
            if self.canvas_4 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_4)
            if self.canvas_4 in self.camera_frames:
                self.camera_frames.remove(self.canvas_4)
            if self.canvas_4 in self.test_canvases:
                self.test_canvases.remove(self.canvas_4)

        elif self.selected_div_4_mode == "検査用画像":
            self.frame_4_label.config(text="検査用画像")
            self.set_center_btn(self.center_btn_4,False)
            self.set_result_label(self.each_result_labels[4],False)
           
            if self.canvas_4 not in self.test_canvases:
                self.test_canvases.append(self.canvas_4)
            if self.canvas_4 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_4)
            if self.canvas_4 in self.camera_frames:
                self.camera_frames.remove(self.canvas_4)
            if self.canvas_4 in self.result_canvases:
                self.result_canvases.remove(self.canvas_4)

        elif self.selected_div_4_mode == "":
            self.frame_4_label.config(text="指定なし")
            self.set_center_btn(self.center_btn_4,False)
            self.set_result_label(self.each_result_labels[4],False)
        
            if self.canvas_4 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_4)
            if self.canvas_4 in self.camera_frames:
                self.camera_frames.remove(self.canvas_4)
            if self.canvas_4 in self.result_canvases:
                self.result_canvases.remove(self.canvas_4)
            if self.canvas_4 in self.test_canvases:
                self.test_canvases.remove(self.canvas_4)


        self.image_ids = {}
        self.update_ready()
        self.rebind_camera_frames()


    def no_5(self,value: str):
        # self.selected_div_4_mode = self.div_4_mode.get()
        self.selected_div_5_mode = value
        if self.selected_div_5_mode == "カメラ映像":
            self.frame_5_label.config(text="カメラ映像")
            self.set_center_btn(self.center_btn_5,True)
            self.set_result_label(self.each_result_labels[5],False)
           
            if self.canvas_5 not in self.camera_canvases:
                self.camera_canvases.append(self.canvas_5)
            if self.frame_5 not in self.camera_frames:
                self.camera_frames.append(self.frame_5)
            if self.canvas_5 in self.result_canvases:
                self.result_canvases.remove(self.canvas_5)
            if self.canvas_5 in self.test_canvases:
                self.test_canvases.remove(self.canvas_5)

        elif self.selected_div_5_mode == "判定画像":
            self.frame_5_label.config(
                text=self.setting.inspection_name_vars[3].get()
            )
            self.set_center_btn(self.center_btn_5,False)
            self.set_result_label(self.each_result_labels[5],True)
            if self.canvas_5 not in self.result_canvases:
                self.result_canvases.append(self.canvas_5)
            if self.canvas_5 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_5)
            if self.canvas_5 in self.camera_frames:
                self.camera_frames.remove(self.canvas_5)
            if self.canvas_5 in self.test_canvases:
                self.test_canvases.remove(self.canvas_5)

        elif self.selected_div_5_mode == "検査用画像":
            self.frame_5_label.config(text="検査用画像")
            self.set_center_btn(self.center_btn_5,False)
            self.set_result_label(self.each_result_labels[5],False)
        
            if self.canvas_5 not in self.test_canvases:
                self.test_canvases.append(self.canvas_5)
            if self.canvas_5 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_5)
            if self.canvas_5 in self.camera_frames:
                self.camera_frames.remove(self.canvas_5)
            if self.canvas_5 in self.result_canvases:
                self.result_canvases.remove(self.canvas_5)

        elif self.selected_div_5_mode == "":
            self.frame_5_label.config(text="指定なし")
            self.set_center_btn(self.center_btn_5,False)
            self.set_result_label(self.each_result_labels[5],False)
          
            if self.canvas_5 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_5)
            if self.canvas_5 in self.camera_frames:
                self.camera_frames.remove(self.canvas_5)
            if self.canvas_5 in self.result_canvases:
                self.result_canvases.remove(self.canvas_5)
            if self.canvas_5 in self.test_canvases:
                self.test_canvases.remove(self.canvas_5)


        self.image_ids = {}
        self.update_ready()
        self.rebind_camera_frames()



    def no_6(self,value: str):
        # self.selected_div_4_mode = self.div_4_mode.get()
        self.selected_div_6_mode = value
        if self.selected_div_6_mode == "カメラ映像":
            self.frame_6_label.config(text="カメラ映像")
            self.set_center_btn(self.center_btn_6,True)
            self.set_result_label(self.each_result_labels[6],False)

            if self.canvas_6 not in self.camera_canvases:
                self.camera_canvases.append(self.canvas_6)
            if self.frame_6 not in self.camera_frames:
                self.camera_frames.append(self.frame_6)
            if self.canvas_6 in self.result_canvases:
                self.result_canvases.remove(self.canvas_6)
            if self.canvas_6 in self.test_canvases:
                self.test_canvases.remove(self.canvas_6)

        elif self.selected_div_6_mode == "判定画像":
            self.frame_6_label.config(
                text=self.setting.inspection_name_vars[4].get()
            )
            self.set_center_btn(self.center_btn_6,False)
            self.set_result_label(self.each_result_labels[6],True)
            if self.canvas_6 not in self.result_canvases:
                self.result_canvases.append(self.canvas_6)
            if self.canvas_6 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_6)
            if self.canvas_6 in self.camera_frames:
                self.camera_frames.remove(self.canvas_6)
            if self.canvas_6 in self.test_canvases:
                self.test_canvases.remove(self.canvas_6)

        elif self.selected_div_6_mode == "検査用画像":
            self.frame_6_label.config(text="検査用画像")
            self.set_center_btn(self.center_btn_6,False)
            self.set_result_label(self.each_result_labels[6],False)
    
            if self.canvas_6 not in self.test_canvases:
                self.test_canvases.append(self.canvas_6)
            if self.canvas_6 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_6)
            if self.canvas_6 in self.camera_frames:
                self.camera_frames.remove(self.canvas_6)
            if self.canvas_6 in self.result_canvases:
                self.result_canvases.remove(self.canvas_6)

        elif self.selected_div_6_mode == "":
            self.frame_6_label.config(text="指定なし")
            self.set_center_btn(self.center_btn_6,False)
            self.set_result_label(self.each_result_labels[6],False)
     
            if self.canvas_6 in self.camera_canvases:
                self.camera_canvases.remove(self.canvas_6)
            if self.canvas_6 in self.camera_frames:
                self.camera_frames.remove(self.canvas_6)
            if self.canvas_6 in self.result_canvases:
                self.result_canvases.remove(self.canvas_6)
            if self.canvas_6 in self.test_canvases:
                self.test_canvases.remove(self.canvas_6)


        self.image_ids = {}
        self.update_ready()
        self.rebind_camera_frames()




# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊


    # 学習、テストUI作成
    def create_ui(self):
# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
        # 学習タブ

        self.train_frame.grid_columnconfigure(0, weight=1)

       
        # 学習画像アップデートボタン
        self.btn_upload = ctk.CTkButton(self.train_frame,text="学習用画像アップロード",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),height=30,
                                    image=self.icon_pic_upload_tk,compound="left",command=self.open_folder)
        
        self.btn_upload.grid(row=0,column=0,padx=20,pady=10,sticky="ew")


        # 矢印
        self.arrow_canvas = tk.Canvas(self.train_frame,bg="#EBEBEB",bd=0,highlightthickness=0,height=30,width=40)
        self.arrow_canvas.grid(row=1,column=0,padx=20,sticky="ew")
        self.arrow_canvas.create_image(140,15,image=self.icon_arrow_tk,anchor="center")


        # アップデート画像のリストボックス
        style = ttk.Style()
        style.configure("train_frame.TLabelframe.Label", background="#EBEBEB",font=("Arial",12,"bold"))  
        style.configure("train_frame.TLabelframe", background="#EBEBEB") 

        # 学習のボックボーン選択
        # self.backbone_labelframe = ttk.LabelFrame(self.train_frame,text="backbone選択",style="train_frame.TLabelframe")
        # self.backbone_labelframe.grid(row=2, column=0,padx=20, sticky="we")

        self.backbone_dropdown = ctk.CTkComboBox(
            self.train_frame,
            values=["tf_mobilenetv3_small_100", "efficientnet_b0"],
            variable=self.backbone_name,
            state="readonly",
            command=self.backbone_select
            
        )
        self.backbone_dropdown.grid(row=2,column=0,padx=20,pady=10,sticky="ew")
        # self.backbone_labelframe.grid_columnconfigure(0, weight=1)
        # self.backbone_dropdown.bind("<<ComboboxSelected>>",self.backbone_select)

        # 矢印
        self.arrow_canvas_2 = tk.Canvas(self.train_frame,bg="#EBEBEB",bd=0,highlightthickness=0,height=30,width=40)
        self.arrow_canvas_2.grid(row=3,column=0,padx=20,sticky="ew")
        self.arrow_canvas_2.create_image(140,15,image=self.icon_arrow_tk,anchor="center")

        self.study_frame = tk.Frame(self.train_frame,bg="#EBEBEB")
        self.study_frame.grid(row=4,column=0,padx=20,pady=10,sticky="ew")

        # 学習ボタン
        self.btn_study = ctk.CTkButton(self.study_frame,text="学習開始",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",17,"bold"),
                                   image=self.icon_study_tk,compound="left",command=self.train)
        self.btn_study.grid(row=0,column=0,sticky="ew")

        # 学習ステータス表示用ラベル
        study_status_frame = ctk.CTkFrame(self.study_frame,fg_color="#EBEBEB",border_color="#9C9C9C",
                          border_width=1,corner_radius=1
                          )
        study_status_frame.grid(row=1,column=0,pady=1,sticky="ew")
        self.study_status = tk.Label(study_status_frame,bg="#EBEBEB",text="未学習",font=("Arial",12,"bold"),fg="#E82A23")
        self.study_status.pack(expand=True,pady=3)
        self.study_frame.grid_columnconfigure(0, weight=1)




        # 画像リスト
        self.image_nameframe = ttk.LabelFrame(self.train_frame,text="学習用画像リスト",style="train_frame.TLabelframe")
        self.image_nameframe.grid(row=5, column=0,padx=20,pady=10, sticky="we")
        self.image_nameframe.grid_columnconfigure(0, weight=1)

        # self.image_name = tk.Label(self.train_frame,text="学習用画像リスト",font=("Arial",13,),bg="#EBEBEB")
        # self.image_name.grid(row=5,column=0,padx=20,pady=5,sticky="w")
        self.image_listbox = tk.Listbox(self.image_nameframe, height=7,selectmode=tk.SINGLE)
        self.image_listbox.grid(row=0,column=0,padx=3,pady=3,sticky="ew")
        
        self.adjust_train_pic= tk.Frame(self.image_nameframe,bg="#EBEBEB")
        self.adjust_train_pic.grid(row=2,column=0,padx=3,pady=5,sticky="ew")

        # 選択画像確認キャンバス
        self.clear_selected_button = ctk.CTkButton(self.adjust_train_pic,text="画像確認",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",13,),width=70,
                                               image=self.icon_check_img_tk,compound="left", command=self.show_train_image)
        self.clear_selected_button.grid(row=0,column=0,padx=2)

        # 選択ファイル削除用ボタン
        self.clear_selected_button = ctk.CTkButton(self.adjust_train_pic,text="削除",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",13,),width=70,
                                               image=self.icon_trash_tk,compound="left", command=self.clear_selected)
        self.clear_selected_button.grid(row=0,column=1,padx=2)
        # 全ファイル削除用ボタン
        self.clear_all_button = ctk.CTkButton(self.adjust_train_pic, text="全削除",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",13,),width=70,
                                          image=self.icon_trash_2_tk,compound="left",command=self.clear_list)
        self.clear_all_button.grid(row=0,column=2,padx=2)
        self.adjust_train_pic.grid_columnconfigure(0, weight=1)
        self.adjust_train_pic.grid_columnconfigure(1, weight=1)
        self.adjust_train_pic.grid_columnconfigure(2, weight=1)

        
        
        self.train_img_canvas = tk.Canvas(self.train_frame,bg="#EBEBEB",width=250,height=250,bd=0,highlightthickness=0)
        self.train_img_canvas.grid(row=8,column=0,padx=20,pady=10)
        

# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
        # テストタブ

        self.test_frame.grid_columnconfigure(0,weight=1)

        upload_frame = ctk.CTkFrame(self.test_frame,fg_color="#EBEBEB"
                          ,corner_radius=6
                          )
        upload_frame.grid(row=0,column=0,padx=20,pady=10,sticky="ew")
        upload_frame.grid_columnconfigure(0, weight=1)

        # テスト画面作成
        self.btn_study = ctk.CTkButton(upload_frame,text="学習データアップロード",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),height=30,
                                   image=self.icon_upload_tk,compound="left",command=self.train_upload)
        self.btn_study.grid(row=0,column=0,sticky="ew")
        upload_status_frame = ctk.CTkFrame(upload_frame,fg_color="#EBEBEB",border_color="#9C9C9C",
                          border_width=1,corner_radius=1
                          )
        upload_status_frame.grid(row=1,column=0,pady=1,sticky="ew")
        self.upload_status = tk.Label(upload_status_frame,bg="#EBEBEB",text="未学習",font=("Arial",11,"bold"),fg="#E82A23")
        self.upload_status.pack(expand=True,pady=3)
        
       # 閾値計算ボタン
        self.btn_calc_inspection_var = ctk.CTkButton(self.test_frame, text="閾値計算モード", fg_color="#D3D3D3",
                                                     hover_color="#A9A9A9",
                                                     border_color="#9C9C9C",
                                                     border_width=1,
                                                     text_color="black",
                                                     corner_radius=6,
                                                     font=("Arial", 18, "bold"),
                                                     height=70,
                                                     command=self.calc_threshold)
        self.btn_calc_inspection_var.grid(row=1, column=0, pady=(0, 5), padx=20, sticky="ew")


        # スコア関係
        score_frame = ctk.CTkFrame(self.test_frame, fg_color="#EBEBEB",
                                   border_color="#9C9C9C",
                                   border_width=1,
                                   corner_radius=1
                                   )
        score_frame.grid(row=2, column=0, padx=20, pady=5, sticky="ew")
        score_frame.grid_columnconfigure(0, weight=1)
        score_frame.grid_columnconfigure(1, weight=1)

        # 閾値＿上
        self.score_high_limit_label = tk.Label(score_frame, text="閾値上", font=("Arial", 14, "bold"), bg="#EBEBEB")
        self.score_high_limit_label.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

        self.spin_var_high = tk.DoubleVar(value=100)
        self.spinbox_t_high = tk.Spinbox(score_frame, from_=0, to=1000, increment=0.01, width=5, font=(
            "", 16, "bold"), justify="right", validate="key", textvariable=self.spin_var_high)
        self.spinbox_t_high.grid(row=0, column=1, padx=5, pady=5, sticky="ew")

        # 閾値＿下
        self.score_low_limit_label = tk.Label(score_frame, text="閾値下", font=("Arial", 14, "bold"), bg="#EBEBEB")
        self.score_low_limit_label.grid(row=1, column=0, padx=5, pady=5, sticky="ew")

        self.spin_var_low = tk.DoubleVar(value=80)
        self.spinbox_t_low = tk.Spinbox(score_frame, from_=0, to=1000, increment=0.01, width=5, font=(
            "", 16, "bold"), justify="right", validate="key", textvariable=self.spin_var_low)
        self.spinbox_t_low.grid(row=1, column=1, padx=5, pady=5, sticky="ew")

        # 許容面積
        self.area_label = tk.Label(score_frame, text="許容面積", font=("Arial", 13, "bold"), bg="#EBEBEB")
        self.area_label.grid(row=2, column=0, padx=5, pady=5, sticky="ew")

        self.spin_var_area = tk.DoubleVar(value=100)
        self.spinbox_area = tk.Spinbox(score_frame, from_=0, to=1000000, increment=0.01, width=5, font=(
            "", 16, "bold"), justify="right", validate="key", textvariable=self.spin_var_area)
        self.spinbox_area.grid(row=2, column=1, padx=5, pady=5, sticky="ew")

        # 許容個数設定
        self.number_piece_label = tk.Label(score_frame, text="許容個数", font=("Arial", 13, "bold"), bg="#EBEBEB")
        self.number_piece_label.grid(row=3, column=0, padx=5, pady=5, sticky="ew")

        self.spin_var_count = tk.IntVar(value=0)
        self.spinbox_number = tk.Spinbox(score_frame, from_=0, to=100, increment=1, width=5, font=(
            "", 16, "bold"), justify="right", validate="key", textvariable=self.spin_var_count)
        self.spinbox_number.grid(row=3, column=1, padx=5, pady=5, sticky="ew")

        # 突出閾値（最大値-中央値。0で無効）
        self.prominence_label = tk.Label(score_frame, text="突出閾値", font=("Arial", 13, "bold"), bg="#EBEBEB")
        self.prominence_label.grid(row=4, column=0, padx=5, pady=5, sticky="ew")
        self.spin_var_prominence = tk.DoubleVar(value=0)
        self.spinbox_prominence = tk.Spinbox(score_frame, from_=0, to=1000, increment=0.01, width=5, font=(
            "", 16, "bold"), justify="right", validate="key", textvariable=self.spin_var_prominence)
        self.spinbox_prominence.grid(row=4, column=1, padx=5, pady=5, sticky="ew")

        self.get_entry_score(self.spin_var_high, self.spin_var_low, self.spin_var_area, self.spin_var_count)

        # 検査モード反映ボタン
        self.btn_apply_var_to_insmode = ctk.CTkButton(self.test_frame, text="検査モード反映", fg_color="#D3D3D3",
                                                      hover_color="#A9A9A9",
                                                      border_color="#9C9C9C",
                                                      border_width=1,
                                                      text_color="black",
                                                      corner_radius=6,
                                                      font=("Arial", 15, "bold"),
                                                      command=self.apply_var_to_insmode)
        self.btn_apply_var_to_insmode.grid(row=3, column=0, columnspan=2, padx=20, pady=5, sticky="ew")


        # 矢印
        self.arrow_canvas_3 = tk.Canvas(self.test_frame,bg="#EBEBEB",bd=0,highlightthickness=0,height=30,width=40)
        self.arrow_canvas_3.grid(row=4,column=0,padx=20,pady=5,sticky="ew")
        self.arrow_canvas_3.create_image(140,15,image=self.icon_arrow_tk,anchor="center")


        # 手動検査
        test_btn_frame = ctk.CTkFrame(self.test_frame,fg_color="#EBEBEB",
                          )
        test_btn_frame.grid(row=5,column=0,padx=20,pady=5,sticky="ew")
        test_btn_frame.grid_columnconfigure(0,weight=1)
        test_btn_frame.grid_columnconfigure(1,weight=1)

        self.btn_pic_test_1 = ctk.CTkButton(test_btn_frame,text="カメラ画像判定",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",12,"bold"),width=120,
                                      image=self.icon_judge_tk,compound="top",command=lambda:self.detection(self.test_image,self.test_image) if self.test_image is not None else 
                                      messagebox.showerror("エラー", "カメラを接続してください"))
        self.btn_pic_test_1.grid(row=0,column=0,padx=3,pady=5,sticky="ew")

        self.btn_pic_test_2 = ctk.CTkButton(test_btn_frame,text="アップロード判定",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",12,"bold"),width=120,
                                      image=self.icon_pic_upload_tk,compound="top",command=self.upload_for_detection)
        self.btn_pic_test_2.grid(row=0,column=1,padx=3,pady=5,sticky="ew")

      
        self.btn_save_result = ctk.CTkButton(test_btn_frame,text="判定画像保存",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),
                                      command=self.save_result_image)
        self.btn_save_result.grid(row=1,column=0,columnspan=2,pady=5,sticky="ew")

        result_label_frame = ctk.CTkFrame(self.test_frame, fg_color="#EBEBEB",)
        result_label_frame.grid(row=6, column=0, padx=20, pady=10, sticky="ew")
        result_label_frame.grid_columnconfigure(0, weight=1)

        self.result_label = tk.Label(result_label_frame, text="", font=("Arial", 45), bg="#EBEBEB")
        self.result_label.grid(row=0, column=0)

        # 各スコア
        self.result_score_label = tk.Label(result_label_frame, text="\n\n", font=("Arial", 20), bg="#EBEBEB")
        self.result_score_label.grid(row=1, column=0, pady=10)
      
        

# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
        # 画像処理タブ


        style = ttk.Style()
        style.configure("Custom.TLabelframe.Label", background="#EBEBEB",font=("Arial",11,"bold"))  # タイトル部分の背景色
        style.configure("Custom.TLabelframe", background="#EBEBEB")  

        # 変換
        self.format_status = 0
        self.image_format_label = ttk.LabelFrame(self.image_op_frame,text="形式変換",style="Custom.TLabelframe")
        self.image_format_label.grid(row=0,column=0,padx=20,pady=10,sticky="we")
        self.hsv_btn = ctk.CTkButton(self.image_format_label,text="HSV変換",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),command=lambda status=1:self.transform_format_status(status,self.hsv_btn))
        self.hsv_btn.pack(side="left", padx=10,pady=5, expand=True)
        self.gray_btn = ctk.CTkButton(self.image_format_label,text="GRAY変換",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),command=lambda status=2:self.transform_format_status(status,self.gray_btn))
        self.gray_btn.pack(side="left", padx=10,pady=5, expand=True)

        # 各処理
        self.filter_label = ttk.LabelFrame(self.image_op_frame,text="フィルタ処理",style="Custom.TLabelframe")
        self.filter_label.grid(row=1,column=0,padx=20,pady=10,sticky="we")

        # 画像範囲設定（マスク、クロップ）
        self.img_area_label = ttk.LabelFrame(self.image_op_frame,text="範囲編集",style="Custom.TLabelframe")
        self.img_area_label.grid(row=2,column=0,padx=20,pady=10,sticky="we")


        self.image_op_frame.grid_columnconfigure(0, weight=1)

        # スライダー長さ
        s_length = 220
        # 各初期値
        self.var_ero = tk.DoubleVar(value=1.0)
        self.var_dil = tk.DoubleVar(value=1.0)
        self.var_gau = tk.DoubleVar(value=1.0)
        self.var_med = tk.DoubleVar(value=1.0)

        self.kernel_scores = []
        self.kernel_score_ero = (round(self.var_ero.get()))*2-1
        self.kernel_scores.append(self.kernel_score_ero)
        self.kernel_score_dil = (round(self.var_dil.get()))*2-1
        self.kernel_scores.append(self.kernel_score_dil)
        self.kernel_score_gau = (round(self.var_gau.get()))*2-1
        self.kernel_scores.append(self.kernel_score_gau)
        self.kernel_score_med = (round(self.var_med.get()))*2-1
        self.kernel_scores.append(self.kernel_score_med)

        
        # 各ラベルとスライダー作成
        self.ero = self.create_label_and_slider(self.filter_label,"収縮",self.var_ero,1.0,5.0,s_length)
        self.dil = self.create_label_and_slider(self.filter_label,"膨張",self.var_dil,1.0,5.0,s_length)
        self.gau = self.create_label_and_slider(self.filter_label,"ぼかし",self.var_gau,1.0,8.0,s_length)
        self.med = self.create_label_and_slider(self.filter_label,"ノイズ除去",self.var_med,1.0,8.0,s_length)


        # 範囲設定用のボタン設置用フレーム
        self.btn_frame = tk.Frame(self.img_area_label,bg="#EBEBEB")
        self.btn_frame.pack(fill="x", padx=3,pady=5,expand=True)
        self.mode_frame = ctk.CTkFrame(self.img_area_label,fg_color="#d3d3d3",
                                       border_color = "#9C9C9C",
                                       border_width=1,
                                       corner_radius=3)
        self.mode_frame.pack(fill="x", padx=3,pady=3,expand=True)
        self.btn_frame.grid_columnconfigure(0, weight=1)
        self.btn_frame.grid_columnconfigure(1, weight=1)
        self.btn_frame.grid_columnconfigure(2, weight=1)
        self.mode_frame.grid_columnconfigure(0, weight=1)
        self.mode_frame.grid_columnconfigure(1, weight=1)
        self.mode_frame.grid_columnconfigure(2, weight=1)






        # 範囲設定用のボタン設置
        self.circle_2_btn = ctk.CTkButton(self.btn_frame,text="  circle  ",fg_color="#f0f0f0",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),width=55,
                          image=self.icon_circle_2_tk,compound="top",command=self.set_mode_a) # 円（２点）用ボタン
        self.circle_2_btn.grid(row=0,column=0,padx=3,pady=2,sticky="ew")
        self.circle_3_btn = ctk.CTkButton(self.btn_frame,text="  circle  ",fg_color="#f0f0f0",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),width=55,
                          image=self.icon_circle_3_tk,compound="top",command=self.set_mode_b) # 円（3点）用ボタン
        self.circle_3_btn.grid(row=0,column=1,padx=3,pady=2,sticky="ew")
        self.rectangle_2_btn = ctk.CTkButton(self.btn_frame,text="rectangle",fg_color="#f0f0f0",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),width=55,
                          image=self.icon_rectangle_2_tk,compound="top",command=self.set_mode_c) # 長方形（２点）用ボタン
        self.rectangle_2_btn.grid(row=0,column=2,padx=3,pady=2,sticky="ew")
        self.mask_btn = ctk.CTkButton(self.mode_frame,text="マスク",fg_color="#f0f0f0",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",13,"bold"),width=60,
                          image=self.icon_mask_tk,compound="top",command=self.make_mask) # マスク用ボタン
        self.mask_btn.grid(row=0,column=0,padx=3,pady=3,sticky="ew")
        self.mask_btn_2 = ctk.CTkButton(self.mode_frame,text="マスク",fg_color="#f0f0f0",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",13,"bold"),width=60,
                          image=self.icon_mask_tk_2,compound="top",command=self.make_mask_2) # マスク用ボタン2
        self.mask_btn_2.grid(row=0,column=1,padx=1,pady=3,sticky="ew")
        self.crop_btn = ctk.CTkButton(self.mode_frame,text="クロップ",fg_color="#f0f0f0",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",13,"bold"),width=60,
                          image=self.icon_crop_tk,compound="top",command=self.make_crop) # クロップ用ボタン
        self.crop_btn.grid(row=0,column=2,padx=3,pady=3,sticky="ew")



        # 範囲設定用初期準備
        self.img_area_op_canvas = None
        self.mode = None  # 初期モード
        self.mask_mode = "OFF"
        self.mask_2_mode = "OFF"
        self.crop_mode = "OFF"

        self.points = []  # クリックした点のリスト
        self.shape = None  # 現在描画中の図形
        self.is_drawing = False  # 現在描画中かどうか
        self.temp_circles = []  # クリック位置を示す円のリスト
        self.circles = []
        self.circles_2 = []
        self.rectangles = []
        self.rectangles_2 = []
        self.crop_rectangle = []

        self.area_mode = "n" # マスク＆クロップをするかの判定用


# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
    
        # self.io_frame.grid_columnconfigure(0,weight=1)
        self.io_labelframe = ctk.CTkFrame(self.io_frame,fg_color="#d3d3d3",border_color="#9C9C9C",
                          border_width=3,corner_radius=6,)
        self.io_labelframe.pack(padx=5,pady=2,expand=True, fill="both")

        self.io_label = ctk.CTkLabel(self.io_labelframe,text="開発中",
                                
                                    text_color="black",
                                    font=("Arial",20,"bold"),)
        self.io_label.pack(expand=True)


# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
    




# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊ 
# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
  








    def create_label_and_slider(self, parent, text, var, min_val, max_val, length):
        # CTkへ最小置換
        frame = ctk.CTkFrame(parent, fg_color="#EBEBEB")
        frame.pack(fill="x", pady=3, expand=True)

        ctk.CTkLabel(frame, text=text, width=10, anchor="w").grid(row=0, column=0, padx=5, sticky="nw")

        # 表示ラベル（元の scale_score）
        if not hasattr(self, "scale_scores"):
            self.scale_scores = []
        disp = ctk.CTkLabel(frame, text=f"{int(round(var.get()))*2 - 1}")
        self.scale_scores.append(disp)
        disp.grid(row=1, column=1, padx=8)

        # スライダーのコールバック（CTkSliderは variable が無い）
        def on_slider(value):
            v = float(value)
            var.set(v)
            disp.configure(text=f"{int(round(v))*2 - 1}")

        # 「整数刻み」にしたい前提なら number_of_steps を範囲幅に
        steps = max(int(max_val - min_val), 1)

        slider = ctk.CTkSlider(
            frame,
            from_=min_val,
            to=max_val,
            number_of_steps=steps,   # 連続値にしたいならこの行を消す
            command=on_slider
        )
        slider.grid(row=1, column=0, padx=5, pady=5, sticky="nw")
        slider.configure(width=max(int(length), 1))   # length=0ガード
        slider.set(var.get())                         # 初期位置

        # ほかの場所で var が変わった場合にも同期したいなら（任意）
        def _trace(*_):
            v = float(var.get())
            disp.configure(text=f"{int(round(v))*2 - 1}")
            slider.set(v)
        try:
            var.trace_add("write", _trace)
        except AttributeError:
            var.trace("w", _trace)



        
    # 形式変換用ステータス変換、ボタンの変色
    def transform_format_status(self,status,btn):
        if self.format_status == status:
            self.format_status = 0
        
        elif self.format_status != status:
            self.format_status = status

        current_color = btn.cget("fg_color")
        new_color = "chartreuse1" if current_color == "#D3D3D3" else "#D3D3D3"
        btn.configure(fg_color=new_color)





    # 形式変換
    def transform_img_format(self,img):
        if self.format_status == 0:
            return img
        elif self.format_status == 1:
            return cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
        elif self.format_status == 2:
            return cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)

        

    # フィルタ処理
    def apply_filter(self, img):
        self.kernel_scores = []
        # スライダーの値を取得し、奇数に調整（1~9のみ）
        self.kernel_score_ero = (round(self.var_ero.get()))*2-1
        self.kernel_scores.append(self.kernel_score_ero)
        self.kernel_score_dil = (round(self.var_dil.get()))*2-1
        self.kernel_scores.append(self.kernel_score_dil)
        self.kernel_score_gau = (round(self.var_gau.get()))*2-1
        self.kernel_scores.append(self.kernel_score_gau)
        self.kernel_score_med = (round(self.var_med.get()))*2-1
        self.kernel_scores.append(self.kernel_score_med)

        # self.scale_score.config(text=f"{self.kernel_scores = []}")


        kernels = []
        for size in self.kernel_scores:
            kernel = np.ones((size, size), np.uint8)
            kernels.append(kernel)

        if self.kernel_scores[0] > 1:
            img = cv2.erode(img, kernels[0], iterations=1)
        if self.kernel_scores[1] > 1:
            img = cv2.dilate(img, kernels[1], iterations=1)
        if self.kernel_scores[2] > 1:
            img = cv2.GaussianBlur(img, (self.kernel_scores[2],self.kernel_scores[2]),0)
        if self.kernel_scores[3] > 1:
            img = cv2.medianBlur(img, self.kernel_scores[3])

        return img
    


# ＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠
# ＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠

    # マスク、クロップ作成


    # モードAに切替
    def set_mode_a(self):
        if self.camera.cameras:
            if not self.mode == "A":
                self.mode = "A"
                # self.reset_edibtn_all()
                self.reset_canvas()
                self.change_modebtn_color(self.circle_2_btn)
            else:
                self.mode = None
                # self.reset_edibtn_all()
                self.reset_modebtn_color(self.circle_2_btn)
                self.img_area_op_canvas.destroy()

        else:
            messagebox.showerror("エラー", "カメラを接続してください")
        # self.reset_canvas()

    # モードBに切替
    def set_mode_b(self):
        if self.camera.cameras:
            if not self.mode == "B":
                self.mode = "B"
                # self.reset_edibtn_all()
                self.reset_canvas()
                self.change_modebtn_color(self.circle_3_btn)
            else:
                self.mode = None
                # self.reset_edibtn_all()
                self.reset_modebtn_color(self.circle_3_btn)
                self.img_area_op_canvas.destroy()
        else:
            messagebox.showerror("エラー", "カメラを接続してください")


    # モードCに切替
    def set_mode_c(self):
        if self.camera.cameras:
            if not self.mode == "C":
                self.mode = "C"
                # self.reset_edibtn_all()
                self.reset_canvas()
                self.change_modebtn_color(self.rectangle_2_btn)
            else:
                self.mode = None
                # self.reset_edibtn_all()
                self.reset_modebtn_color(self.rectangle_2_btn)
                self.img_area_op_canvas.destroy()
                self.rectangles = []
                self.rectangles_2 = []

        else:
            messagebox.showerror("エラー", "カメラを接続してください")



    def change_modebtn_color(self,btn):
        self.circle_2_btn.configure(fg_color="#D3D3D3")
        self.circle_3_btn.configure(fg_color="#D3D3D3")
        self.rectangle_2_btn.configure(fg_color="#D3D3D3")
        btn.configure(fg_color="chartreuse1")

    def reset_modebtn_color(self,btn):
        btn.configure(fg_color="#D3D3D3")
        
    def reset_modebtn_all(self):
        self.circle_2_btn.configure(fg_color="#D3D3D3")
        self.circle_3_btn.configure(fg_color="#D3D3D3")
        self.rectangle_2_btn.configure(fg_color="#D3D3D3")
        self.mode = None
        self.points = []
        self.shape = None
        self.is_drawing = False
        self.temp_circles = []
        self.circles = []
        self.circles_2 = []
        self.rectangles = []
        self.rectangles_2 = []

        

    def reset_edibtn_all(self):
        # self.mask_mode ="OFF"
        # self.crop_mode = "OFF"
        self.mask_btn.configure(fg_color="#D3D3D3")
        self.crop_btn.configure(fg_color="#D3D3D3")

    def reset_canvas(self):
        if self.img_area_op_canvas:
            # 一度削除
            self.img_area_op_canvas.destroy()
        else:
            pass

        # 作り直し
        self.height_mask = self.height_now
        self.width_mask = self.width_now
        x_c = self.camera_canvases[0].winfo_width() 
        y_c = self.camera_canvases[0].winfo_height() 
        x_f = self.camera_frames[0].winfo_width() 
        y_f = self.camera_frames[0].winfo_height() 
        a = (x_c-x_f)//2
        b = (y_c-y_f)//2
        w = self.width_mask // 2
        h = self.height_mask // 2
        image_x, image_y = self.camera_canvases[0].coords(self.image_ids[self.camera_canvases[0]])
        p = image_x-a-w
        q = image_y-b-h
        self.canvas_x = self.now_img.width() // 2
        self.canvas_y = self.now_img.height() // 2
        self.img_area_op_canvas = tk.Canvas(self.camera_frames[0],width = self.width_mask,height = self.height_mask ,bg="black",bd=0,highlightthickness=0) 
        self.img_area_op_canvas.place(x=p,y=q)
        self.img_area_op_canvas.update_idletasks() 

        # self.img_area_op_canvas.delete("all")
        img=self.now_img
        self.img_area_op_canvas.create_image(self.canvas_x,self.canvas_y,image=img,anchor="center")
        self.img_area_op_canvas.img=img

        # キャンバスイベント
        self.img_area_op_canvas.bind("<Button-1>", self.on_click)
        self.img_area_op_canvas.bind("<Motion>", self.on_move)

        # self.points = []
        # self.shape = None
        # self.is_drawing = False
        # self.temp_circles = []
        # self.circles = []
        # self.rectangles = []
        
        

    # クリック時の処理
    def on_click(self, event):
        if self.mode == "A":
            self.handle_mode_a_click(event)
        elif self.mode == "B":
            self.handle_mode_b_click(event)
        elif self.mode == "C":
            self.handle_mode_c_click(event)

    # モードAのクリック処理
    def handle_mode_a_click(self, event):
        if not self.is_drawing:
            self.points = [(event.x, event.y)]
            self.shape = self.img_area_op_canvas.create_oval(event.x, event.y, event.x, event.y, outline="red", width=2)
            self.is_drawing = True
        else:
            self.points.append((event.x, event.y))
            (x0,y0) = self.points[0]
            (x1,y1) = self.points[1]
            r = math.sqrt((x0 - x1) ** 2 + (y0 - y1) ** 2)
            if self.mask_mode != "ON" and self.mask_2_mode != "ON":
                self.circles.append((self.points[0],r))
            if self.mask_mode == "ON" or self.mask_2_mode == "ON":
                self.circles_2 .append((self.points[0],r))
            self.is_drawing = False


    # クリックBのクリック処理
    def handle_mode_b_click(self, event):
        if len(self.points) < 2:
            self.points.append((event.x, event.y))
            self.temp_circles.append(self.img_area_op_canvas.create_oval(event.x-3, event.y-3, event.x+3, event.y+3, fill="red"))
        elif len(self.points) == 2:
            self.points.append((event.x, event.y))
            self.temp_circles.append(self.img_area_op_canvas.create_oval(event.x-3, event.y-3, event.x+3, event.y+3, fill="red"))
            center_x, center_y, radius = self.calculate_circumcircle(*self.points)
            if self.mask_mode != "ON" and self.mask_2_mode != "ON":
                self.circles.append(((center_x,center_y),radius))
            if self.mask_mode == "ON" or self.mask_2_mode == "ON":
                self.circles_2.append(((center_x,center_y),radius))

            if center_x is not None:
                self.shape = self.img_area_op_canvas.create_oval(center_x - radius, center_y - radius, center_x + radius, center_y + radius, outline="red", width=2)
            self.is_drawing = False
            self.points = []

    # モードCのクリック処理
    def handle_mode_c_click(self, event):
        if not self.is_drawing:
            # 1回目のクリックで左上の点を決定
            self.points = [(event.x, event.y)]
            self.shape = self.img_area_op_canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="red", width=2)
            self.is_drawing = True
        else:
            # 2回目のクリックで長方形を確定
            self.points.append((event.x, event.y))
            if self.mask_mode != "ON" and self.mask_2_mode != "ON":
                self.rectangles.append((self.points[0],self.points[1]))
            if self.mask_mode == "ON" or self.mask_2_mode == "ON":
                self.rectangles_2.append((self.points[0],self.points[1]))
            self.is_drawing = False


            # self.img_area_op_canvas.itemconfig(self.shape, outline="black")

    # マウス移動時のリアルタイム図形作成
    def on_move(self, event):
        if self.mode == "A" and self.is_drawing and self.points:
            center_x, center_y = self.points[0]
            radius = ((event.x - center_x) ** 2 + (event.y - center_y) ** 2) ** 0.5
            self.img_area_op_canvas.coords(self.shape, center_x - radius, center_y - radius, center_x + radius, center_y + radius)
            

        elif self.mode == "B" and len(self.points) == 2:
            temp_points = self.points + [(event.x, event.y)]
            center_x, center_y, radius = self.calculate_circumcircle(*temp_points)
            if center_x is not None:
                if self.shape:
                    self.img_area_op_canvas.delete(self.shape)
                self.shape = self.img_area_op_canvas.create_oval(center_x - radius, center_y - radius, center_x + radius, center_y + radius, outline="red", width=2)

        elif self.mode == "C" and self.is_drawing and self.points:
            x1, y1 = self.points[0]
            self.img_area_op_canvas.coords(self.shape, x1, y1, event.x, event.y)

    # # 3点を通る円の半径と中心の計算
    
    def calculate_circumcircle(self, p1, p2, p3):
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3

        mid_x1, mid_y1 = (x1 + x2) / 2, (y1 + y2) / 2
        mid_x2, mid_y2 = (x2 + x3) / 2, (y2 + y3) / 2
        dx1, dy1 = x2 - x1, y2 - y1
        dx2, dy2 = x3 - x2, y3 - y2

        # 傾きを計算（垂直な場合は無限大を代入）
        slope1 = None if dy1 == 0 else -dx1 / dy1
        slope2 = None if dy2 == 0 else -dx2 / dy2

        # 平行な場合（円を計算できない）
        if slope1 == slope2:
            return None, None, None

        # 垂直な直線の処理
        if slope1 is None:  # 1本目の線が垂直（x1-x2が一定）
            center_x = mid_x1
            center_y = slope2 * (center_x - mid_x2) + mid_y2
        elif slope2 is None:  # 2本目の線が垂直（x2-x3が一定）
            center_x = mid_x2
            center_y = slope1 * (center_x - mid_x1) + mid_y1
        else:
            # 一般的なケース
            center_x = (slope1 * mid_x1 - slope2 * mid_x2 + mid_y2 - mid_y1) / (slope1 - slope2)
            center_y = slope1 * (center_x - mid_x1) + mid_y1

        # 半径を計算
        radius = ((center_x - x1) ** 2 + (center_y - y1) ** 2) ** 0.5
        # print(f"三点指定の円：{center_x}、{center_y}、{radius}")
        return center_x, center_y, radius
    


    # マスク作成、カメラ画像への反映
    def make_mask(self):
        if self.mode != None and self.mask_mode != "ON":
            self.mask_mode = "ON"
            self.mask_btn.configure(fg_color="chartreuse1")
            if self.img_area_op_canvas:
                self.img_area_op_canvas.destroy()
            else:
                pass
                
            if self.mask_2_mode == "ON":
                self.circle_2_btn['state'] = 'disabled'
                self.circle_3_btn['state'] = 'disabled'
                self.rectangle_2_btn['state'] = 'disabled'
            self.crop_btn['state'] = 'disabled'


            self.mask = np.zeros((self.height_mask, self.width_mask), dtype=np.uint8) 
            # print((self.height_mask, self.width_mask))
            if self.mode == "A":
                self.area_mode = "a_m"
                if self.mask_2_mode != "ON":
                    for (x, y), r in self.circles:
                        cv2.ellipse(self.mask, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 255, thickness=-1)
                if self.mask_2_mode =="ON":
                    for (x, y), r in self.circles_2:
                        cv2.ellipse(self.mask, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 255, thickness=-1)
                self.reset_modebtn_all()



            elif self.mode == "B":
                self.area_mode = "b_m"
                if self.mask_2_mode != "ON":
                    for (x, y), r in self.circles:
                        cv2.ellipse(self.mask, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 255, thickness=-1)
                if self.mask_2_mode =="ON":
                    for (x, y), r in self.circles_2:
                        cv2.ellipse(self.mask, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 255, thickness=-1)
                self.reset_modebtn_all()

            elif self.mode == "C":
                self.area_mode = "c_m"
                if self.mask_2_mode != "ON":
                    for (x1,y1),(x2,y2) in self.rectangles:
                        cv2.rectangle(self.mask,(x1,y1),(x2,y2),255, thickness=-1)
                if self.mask_2_mode == "ON":
                    for (x1,y1),(x2,y2) in self.rectangles_2:
                        cv2.rectangle(self.mask,(x1,y1),(x2,y2),255, thickness=-1)
                self.reset_modebtn_all()


            

        elif self.mask_mode =="ON":
            self.mask_mode = "OFF"
            self.mode = "OFF"
            self.mask_btn.configure(fg_color="#D3D3D3")
            self.circle_2_btn['state'] = 'active'
            self.circle_3_btn['state'] = 'active'
            self.rectangle_2_btn['state'] = 'active'
            if self.mask_2_mode != "ON":
                self.crop_btn['state'] = 'active'
            self.reset_modebtn_all()
            if self.img_area_op_canvas:
                self.img_area_op_canvas.destroy()
            else:
                pass

        else:
            messagebox.showerror("エラー", "範囲を指定してください")


    def make_mask_2(self):
        if self.mode != None and self.mask_2_mode != "ON":
            self.mask_2_mode = "ON"
            self.mask_btn_2.configure(fg_color="chartreuse1")
            if self.img_area_op_canvas:
                self.img_area_op_canvas.destroy()
            else:
                pass
                
            if self.mask_mode == "ON":
                self.circle_2_btn['state'] = 'disabled'
                self.circle_3_btn['state'] = 'disabled'
                self.rectangle_2_btn['state'] = 'disabled'
            self.crop_btn['state'] = 'disabled'


            self.mask_2 = np.full((self.height_mask, self.width_mask),255, dtype=np.uint8) 
            if self.mode == "A":
                self.area_mode = "a_m"
                if self.mask_mode != "ON":
                    for (x, y), r in self.circles:
                        cv2.ellipse(self.mask_2, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 0, thickness=-1)
                if self.mask_mode =="ON":
                    for (x, y), r in self.circles_2:
                        cv2.ellipse(self.mask_2, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 0, thickness=-1)
                self.reset_modebtn_all()



            elif self.mode == "B":
                self.area_mode = "b_m"
                if self.mask_mode != "ON":
                    for (x, y), r in self.circles:
                        cv2.ellipse(self.mask_2, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 0, thickness=-1)
                if self.mask_mode =="ON":
                    for (x, y), r in self.circles_2:
                        cv2.ellipse(self.mask_2, (int(x), int(y)), (int(r), int(r)), 0, 0, 360, 0, thickness=-1)
                self.reset_modebtn_all()


            elif self.mode == "C":
                self.area_mode = "c_m"
                if self.mask_mode != "ON":
                    for (x1,y1),(x2,y2) in self.rectangles:
                        cv2.rectangle(self.mask_2,(x1,y1),(x2,y2),0, thickness=-1)
                if self.mask_mode == "ON":
                    for (x1,y1),(x2,y2) in self.rectangles_2:
                        cv2.rectangle(self.mask_2,(x1,y1),(x2,y2),0, thickness=-1)
                self.reset_modebtn_all()

            

        elif self.mask_2_mode =="ON":
            self.mask_2_mode = "OFF"
            self.mode = "OFF"
            self.mask_btn_2.configure(fg_color="#D3D3D3")
            self.circle_2_btn['state'] = 'active'
            self.circle_3_btn['state'] = 'active'
            self.rectangle_2_btn['state'] = 'active'
            if self.mask_mode != "ON":
                self.crop_btn['state'] = 'active'
            self.reset_modebtn_all()
            if self.img_area_op_canvas:
                self.img_area_op_canvas.destroy()
            else:
                pass

        else:
            messagebox.showerror("エラー", "範囲を指定してください")

    









    def make_crop(self):
        self.crop_x = None
        if self.mode != None and self.crop_mode != "ON":
        
            if self.mode == "A" or self.mode == "B":
                messagebox.showerror("エラー", "円形でのクロップはできません")

            elif self.mode == "C":
                if len(self.rectangles) != 1 :
                    messagebox.showerror("エラー", "指定範囲を1つにしてください")
                else:
                    self.crop_mode = "ON"
                    self.crop_btn.configure(fg_color="chartreuse1")
                    self.crop_rectangle = []
                    self.crop_rectangle.append(self.rectangles[0])
                    self.crop_x = self.width_mask

                    
                    if self.img_area_op_canvas:
                        self.img_area_op_canvas.destroy()
                    else:
                        pass
                    # self.circle_2_btn['state'] = 'disabled'
                    # self.circle_3_btn['state'] = 'disabled'
                    # self.rectangle_2_btn['state'] = 'disabled'
                    self.reset_modebtn_all()
                    for canvas in self.camera_canvases:
                        canvas.delete("all")
                    self.image_ids = {}
                    
        elif self.crop_mode == "ON":
            self.crop_mode = "OFF"
            self.mode = "OFF"
            self.crop_btn.configure(fg_color="#D3D3D3")
            self.crop_rectangle = []
            # self.circle_2_btn['state'] = 'active'
            # self.circle_3_btn['state'] = 'active'
            # self.rectangle_2_btn['state'] = 'active'
            
            self.reset_modebtn_all()
            if self.img_area_op_canvas:
                self.img_area_op_canvas.destroy()
            else:
                pass

        else:
            messagebox.showerror("エラー", "範囲を指定してください")        





    def resize_mask_original(self):
        self.mask_resized_original = cv2.resize(self.mask,(self.cropped_width_original,self.cropped_height_original))

    def resize_mask_original_2(self):
        self.mask_resized_original_2 = cv2.resize(self.mask_2,(self.cropped_width_original,self.cropped_height_original))


    def re_coord_original(self):
        re = self.x_cam / self.crop_x
        self.re_x1_original = round(self.crop_x1*re)
        self.re_x2_original = round(self.crop_x2*re)
        self.re_y1_original = round(self.crop_y1*re)
        self.re_y2_original = round(self.crop_y2*re)


# ＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠
# ＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠＠


    

# ＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊＊
    # 学習のbackbone選択
    def backbone_select(self,value:str):
            # self.selected_backbone = self.backbone_name.get()
            self.selected_backbone = value
            self.patchcore_detection.backbone_name = self.selected_backbone
            self.patchcore_detection.model = PatchCore(backbone_name=self.selected_backbone)

    # 学習用画像のアップロード
    def open_folder(self):
        self.file_paths = filedialog.askopenfilenames(
            initialdir=self.last_uplord_img_path,
            title="Select Image Files",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.gif *.bmp")]
        )
        if self.file_paths:
            self.last_uplord_img_path = os.path.dirname(self.file_paths[0])
            self.add_images_to_list(self.file_paths)

    def add_images_to_list(self,file_paths):
        for fp in file_paths:
            if fp not in self.train_images:
                self.train_images.append(fp)
                self.image_listbox.insert(tk.END, os.path.basename(fp))
            else:
                messagebox.showinfo("Duplicate Image", f"{os.path.basename(fp)} は選択済みです")


    # 選択ファイル削除
    def clear_selected(self):
        self.selected_indices = list(self.image_listbox.curselection())
        self.selected_indices.reverse()  
        for index in self.selected_indices:
            file_name = self.image_listbox.get(index)
            full_path = next((path for path in self.train_images if os.path.basename(path) == file_name), None)
            if full_path:
                self.train_images.remove(full_path)
            self.image_listbox.delete(index)
    # 全削除
    def clear_list(self):
        self.train_images.clear()
        self.image_listbox.delete(0, tk.END)

    # 学習画像確認
    def show_train_image(self):
        self.show_img_indices = self.image_listbox.curselection()

        if not self.show_img_indices:
            messagebox.showwarning("警告", "画像を1つ選択してください。")
            return

        if len(self.show_img_indices) > 1:
            messagebox.showwarning("警告", "1つだけ選択してください。")
            return

        # 1つだけ選択されている場合
        self.show_img_index = self.show_img_indices[0]
        self.img_name = self.image_listbox.get(self.show_img_index)
        self.full_path = next((path for path in self.train_images if os.path.basename(path) == self.img_name), None)
        if self.full_path:
            img = Image.open(self.full_path)
            max_size = 250  # 長辺のサイズ（キャンバスの最大長さ）
            w, h = img.size
            if w > h:  # 横長の画像
                new_w = max_size
                new_h = int(h * (max_size / w))
            else:  # 縦長 or 正方形
                new_h = max_size
                new_w = int(w * (max_size / h))

            img = img.resize((new_w, new_h), Image.LANCZOS)
            self.img_tk = ImageTk.PhotoImage(img)

            if not hasattr(self,"recog_img"):
                self.recog_img = self.train_img_canvas.create_image(125, 125,image=self.img_tk)
            else:
                self.train_img_canvas.itemconfig(self.recog_img,image = self.img_tk)

    
    

    # 学習
    def train(self):    
        self.get_size()

        if len(self.train_images) >= 3:
            print(self.selected_backbone)
            self.study_status.config(text="学習中",fg="orange")
            self.study_status.update_idletasks()  # すぐUI更新
            self.root.after(100, self.start_training)  # 100ms後に学習開始
        else:
            messagebox.showerror("エラー", "3つ以上サンプルが必要です")

    def start_training(self):
        self.patchcore_detection.train_model(self.train_images, self.size)
        self.judge_train()
        
     
    def judge_train(self):
        if self.patchcore_detection.Train_status:
            self.root.after(200,self.judge_train)
        else: 
            self.study_status.config(text="学習完了",fg="blue")
            self.upload_status.config(text="学習完了",fg="blue")




    # 学習済みのデータのアップロード
    def train_upload(self):        
        if not self.patchcore_detection.load_already_trained():
            return
        tarain_data_name = os.path.basename(self.patchcore_detection.train_folder_selected[0])
        self.clear_list()
        self.add_images_to_list(self.patchcore_detection.trained_img_paths)
        self.upload_status.config(text=f"学習データ：{tarain_data_name}", fg="blue")
        if self.patchcore_detection.train_folder_selected[0]:
            if num > 1:
                self.upload_chek_label[0].config(text=f"学習データ_1：{tarain_data_name}", fg="blue")
            else:
                self.upload_chek_label[0].config(text=f"学習データ：{tarain_data_name}", fg="blue")
        self.set_size_entry()

    def set_size_entry(self):
        first_path = self.train_images[0]
        with Image.open(first_path) as img:
            w, h = img.size

        self.value_x.set(w)
        self.value_y.set(h)
        self.get_size()








    # 設定異常値入手
    def get_entry_score(self, entry_top, entry_low, area_entry, number_entry, prominence_entry=None):
        # self.score = self.score_entry.get()
        t_high = entry_top.get()
        if t_high == "":  # 入力が空の場合
            messagebox.showerror("エラー", "異常値を設定してください")
        else:
            try:
                self.t_high = t_high
            except ValueError:  # 数値に変換できない場合
                messagebox.showerror("エラー", "正しい数値を入力してください")

        t_low = entry_low.get()
        if t_low == "":  # 入力が空の場合
            messagebox.showerror("エラー", "異常値を設定してください")
        else:
            try:
                self.t_low = t_low
            except ValueError:  # 数値に変換できない場合
                messagebox.showerror("エラー", "正しい数値を入力してください")

        area = area_entry.get()
        if area == "":  # 入力が空の場合
            messagebox.showerror("エラー", "許容面積を設定してください")
        else:
            try:
                self.t_area = area
            except ValueError:  # 数値に変換できない場合
                messagebox.showerror("エラー", "正しい数値を入力してください")

        # 突出閾値（引数優先、無ければデバッグ画面のスピン、どちらも無ければ0=無効）
        try:
            if prominence_entry is not None:
                self.t_prominence = float(prominence_entry.get())
            elif hasattr(self, "spin_var_prominence"):
                self.t_prominence = float(self.spin_var_prominence.get())
            else:
                self.t_prominence = 0.0
        except Exception:
            self.t_prominence = 0.0

        number = number_entry.get()
        if number == "":  # 入力が空の場合
            messagebox.showerror("エラー", "許容個数を設定してください")
        else:
            try:
                self.t_count = int(number)
            except ValueError:  # 数値に変換できない場合
                messagebox.showerror("エラー", "正しい数値を入力してください")


    def apply_var_to_insmode(self):
        # まず今の入力値を取得
        self.get_entry_score(
            self.spin_var_high,
            self.spin_var_low,
            self.spin_var_area,
            self.spin_var_count
        )

        # 反映する値
        threshold_values = [
            self.t_high,
            self.t_low,
            self.t_area,
            self.t_count,
            getattr(self, "t_prominence", 0.0)
        ]

        # どの検査に反映するか選ぶポップアップ
        self.show_select_inspection_popup(threshold_values)
    
    def show_select_inspection_popup(self, threshold_values):
        win = ctk.CTkToplevel(self.root)
        win.title("反映先選択")
        win.geometry("500x350")
        win.transient(self.root)

        # 前面に出す
        win.lift()
        win.focus_force()

        label = ctk.CTkLabel(
            win,
            text="どの検査閾値に設定しますか？",
            font=("Arial", 22, "bold"),
            text_color="black"
        )
        label.pack(pady=30)

        btn_frame = ctk.CTkFrame(
            win,
            fg_color="transparent"
        )
        btn_frame.pack(pady=20)

        # inspection_var の行数を使う
        num = len(self.setting.inspection_var)

        def apply_to_index(target_i):
            self.setting.apply_threshold_values(target_i, threshold_values)
            win.destroy()

        for i in range(num):
            ctk.CTkButton(
                btn_frame,
                text=f"検査 {i + 1}",
                fg_color="#D3D3D3",
                hover_color="#A9A9A9",
                border_color="#9C9C9C",
                border_width=1,
                text_color="black",
                corner_radius=6,
                font=("Arial", 18, "bold"),
                width=140,
                height=55,
                command=lambda idx=i: apply_to_index(idx)
            ).grid(row=i // 2, column=i % 2, padx=15, pady=10)

        ctk.CTkButton(
            win,
            text="キャンセル",
            fg_color="#D3D3D3",
            hover_color="#A9A9A9",
            border_color="#9C9C9C",
            border_width=1,
            text_color="black",
            corner_radius=6,
            font=("Arial", 16),
            width=140,
            height=45,
            command=win.destroy
        ).pack(pady=20)

        win.update_idletasks()
        win.grab_set()


    # 画像アップロードでの異常検知
    def upload_for_detection(self):
        self.test_file_paths = filedialog.askopenfilenames(
            title="Select Image Files",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.gif *.bmp")]
        )
    
        if not self.test_file_paths:
            return  # 何も選択されなかった場合は終了
        
        # self.get_size()

        # 画像が2枚以上選ばれた場合の警告
        if len(self.test_file_paths) > 1:
            messagebox.showwarning("警告", "画像を1枚だけ選択してください。")
            return  # 処理を終了

        # 1枚のみ選択されている場合
        image_path = self.test_file_paths[0]
        self.image_a = Image.open(image_path).convert('RGB').resize(self.size)

        image_array = np.array(self.image_a)
        resized = self.resize_to_show(image_array)

        # image_bに変換
        self.image_b = Image.fromarray(image_array)

        self.image_b_resized = Image.fromarray(resized)
        self.image_c = ImageTk.PhotoImage(self.image_b_resized)
        if not hasattr(self, 'test_image_refs'):
            self.test_image_refs = {}

        if not hasattr(self, 'test_ids'):
            self.test_ids = {}

        for canvas in self.test_canvases:
            x = canvas.winfo_width() // 2
            y = canvas.winfo_height() // 2
            # print(x, y)

            self.test_image_refs[canvas] = self.image_c

            if canvas not in self.test_ids:  # 初回描画
                self.test_ids[canvas] = canvas.create_image(x, y, image=self.image_c, anchor="center")
                # print("1")
            else:  # 画像更新
                canvas.itemconfig(self.test_ids[canvas], image=self.image_c)
                # print("2")

        self.detection(self.image_a,self.image_b)


    # 異常検出部
    def detection(self, img_base, img_test):
        if not self.camera.cameras and img_base == self.test_image:
            messagebox.showerror("エラー", "カメラを接続してください")
            return

        self.test_start_1 = time.perf_counter()
        # self.start = time.perf_counter()
        if not self.patchcore_detection.image_path_for_size:
            messagebox.showerror("エラー", "未学習状態です")
            return

        size = self.get_inspection_size()
        self.get_entry_score(self.spin_var_high, self.spin_var_low, self.spin_var_area, self.spin_var_count)

        self.result_base_ready = np.array(img_base)
        self.result_base = cv2.resize(self.result_base_ready, self.size)
        self.test_base_map = cv2.cvtColor(self.result_base, cv2.COLOR_BGR2RGB)

        self.test_start_2 = time.perf_counter()

        self.patchcore_detection.run_anomaly_detection(img_test, size, self.t_low)

        self.test_end_2 = time.perf_counter()
        detec_time = self.test_end_2 - self.test_start_2
        print(f"判定時間: {detec_time:.3f} 秒")

        map = self.patchcore_detection.thresholded_map

        map_for_score = self.patchcore_detection.anomaly_map_resized

        binmask = (map > 0).astype(np.uint8)

        #################################################
        # 端の無視：上下左右それぞれ5%
        #################################################
        h, w = binmask.shape[:2]

        edge_ratio = 0.05
        x_margin = int(w * edge_ratio)
        y_margin = int(h * edge_ratio)

        # 上
        binmask[:y_margin, :] = 0
        map_for_score[:y_margin, :] = 0


        # 下
        binmask[h - y_margin:, :] = 0
        map_for_score[h - y_margin:, :] = 0


        # 左
        binmask[:, :x_margin] = 0
        map_for_score[:, :x_margin] = 0


        # 右
        binmask[:, w - x_margin:] = 0
        map_for_score[:, w - x_margin:] = 0

        self.masked_map_max_score = map_for_score.max()
        self.calc_prominence(map_for_score)


        binmask_u8 = binmask * 255

        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            binmask_u8,
            connectivity=8
        )

        kept_labels = []
        self.areas = []
        for i in range(1, num):  # 0は背景
            area = stats[i, cv2.CC_STAT_AREA]
            # print(area)
            if area >= self.t_area:
                self.areas.append(area)
                kept_labels.append(i)

        keep_mask = np.isin(labels, kept_labels).astype(np.uint8) * 255
        self.anomaly_count = len(kept_labels)

        masked_map = map * (keep_mask > 0)

        map_normalized = cv2.normalize(masked_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        self.thresholed_map_rgb = cv2.applyColorMap(map_normalized, cv2.COLORMAP_JET)
        self.thresholed_map_rgb = cv2.cvtColor(self.thresholed_map_rgb, cv2.COLOR_BGR2RGB)

        alpha = 0.5  # 背景の透明度
        beta = 0.8   # 異常マップの透明度
        self.result_map = cv2.addWeighted(self.test_base_map, alpha, self.thresholed_map_rgb, beta, 0)

        # 表示用変換作業
        self.resized = self.resize_to_show(self.result_map)
        self.image_pil = Image.fromarray(self.resized)
        self.result_map_tk = ImageTk.PhotoImage(self.image_pil)

        # 結果表示＆NG判定
        self.judge()
        self.test_end_1 = time.perf_counter()
        detec_time = self.test_end_1 - self.test_start_1
        print(f"判定時間ー合計: {detec_time:.3f} 秒")
               
    
    def calc_prominence(self, score_map):
        """突出度（最大値-中央値）を計算して self.prominence に入れる。"""
        a = np.asarray(score_map, dtype=np.float64)
        vals = a[a > 0] if np.any(a > 0) else a
        self.prominence = prominence_scores(vals)["prominence"]
        return self.prominence

    def is_prominence_check(self):
        t = getattr(self, "t_prominence", 0.0) or 0.0
        return t > 0 and getattr(self, "prominence", 0.0) >= t

    def judge(self):

        self.result = None
        # 結果画像表示
        if not hasattr(self, 'result_image_refs'):
            self.result_image_refs = {}
      

        for canvas in self.result_canvases_2:
            x = canvas.winfo_width() // 2
            y = canvas.winfo_height() // 2
            # print(x, y)

            self.result_image_refs[canvas] = self.result_map_tk

            if canvas not in self.result_ids:  # 初回描画
                self.result_ids[canvas] = canvas.create_image(x, y, image=self.result_map_tk, anchor="center")
                
            else:  # 画像更新
                canvas.itemconfig(self.result_ids[canvas], image=self.result_map_tk)
             

        
        # 結果スコア表示＆NG判定
        ###########################################
        # NGの場合
        ###########################################
        if self.t_high <= self.masked_map_max_score:
            # スコア表示
            self.max_area = max(self.areas) if self.areas else "ー"
            self.result_score_label.config(
                text=f"最大スコア：{self.masked_map_max_score:.2f}\n最大超過面積：{self.max_area}\n面積超過個数：{self.anomaly_count}\n突出度：{getattr(self, 'prominence', 0.0):.2f}",
                font=("Arial", 16), fg="red"
            )

            # 判定表示を更新
            self.result_label.config(text=" NG ", bg="#E82A23", fg="white")

            self.result = "ng"

            time = datetime.now().strftime("%Y%m%d_%H%M%S")
            result_path = self.result_path_temp / f"{time}_result.png"
            orig_path = self.result_path_temp / f"{time}_original.png"

            result_pil = Image.fromarray(self.result_map)
            original_pil = Image.fromarray(self.result_base)

            result_pil.save(result_path)
            original_pil.save(orig_path)

        elif self.is_prominence_check() or (self.t_low <= self.masked_map_max_score < self.t_high and self.t_count < self.anomaly_count):
            # スコア表示
            self.max_area = max(self.areas) if self.areas else "ー"
            self.result_score_label.config(
                text=f"最大スコア：{self.masked_map_max_score:.2f}\n最大超過面積：{self.max_area}\n面積超過個数：{self.anomaly_count}\n突出度：{getattr(self, 'prominence', 0.0):.2f}",
                font=("Arial", 16), fg="orange"
            )

            # 判定表示を更新
            self.result_label.config(text="CHECK", bg="orange", fg="white")

            self.result = "check"

            time = datetime.now().strftime("%Y%m%d_%H%M%S")
            result_path = self.result_path_temp / f"{time}_result.png"
            orig_path = self.result_path_temp / f"{time}_original.png"

            result_pil = Image.fromarray(self.result_map)
            original_pil = Image.fromarray(self.result_base)

            result_pil.save(result_path)
            original_pil.save(orig_path)

        else:
            self.max_area = max(self.areas) if self.areas else "ー"
            self.result_score_label.config(
                text=f"最大スコア：{self.masked_map_max_score:.2f}\n最大超過面積：{self.max_area}\n面積超過個数：{self.anomaly_count}\n突出度：{getattr(self, 'prominence', 0.0):.2f}",
                font=("Arial", 16), fg="#499827"
            )

            # 判定表示を更新
            self.result_label.config(text=" OK ", bg="#499827", fg="white")

            self.result = "ok"




    def calc_threshold(self):
        if not hasattr(self, "calc") or self.calc is None:
            self.calc = Threshold(self.root, self)
        else:
            self.calc.open_threshold_popup(self.root)






    def resize_to_show(self, img):
        # print(self.div_number)
        h, w = img.shape[:2]

        if self.div_number == "1":
            max_w, max_h = 1300, 800
        elif self.div_number == "2":
            max_w, max_h = 1300, 400
        elif self.div_number == "3":
            max_w, max_h = 650, 800
        elif self.div_number == "4":
            max_w, max_h = 650, 400
        else:
            max_w, max_h = 450, 400

        # 縦横のスケールを計算
        scale_w = max_w / w
        scale_h = max_h / h

        # 小さい方のスケールでアスペクト比を維持
        scale = min(scale_w, scale_h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        img_resized = cv2.resize(img, (new_w, new_h))
        return img_resized




    def rebind_camera_frames(self):
        for frame in self.camera_frames:
            frame.bind("<Enter>", lambda e, f=frame: self.enable_scroll(f))
            frame.bind("<Leave>", lambda e, f=frame: self.disable_scroll(f))

        
    def enable_scroll(self, frame):

        frame.bind_all("<Button-4>", self.scroll_up)
        frame.bind_all("<Button-5>", self.scroll_down)

    def disable_scroll(self, frame):
        frame.unbind_all("<Button-4>")
        frame.unbind_all("<Button-5>")





    def update_ready(self):
        self.drag_data = {}  # 各キャンバスごとのドラッグデータ管理

        # print("バインド対象のキャンバス:", self.camera_canvases)

        for canvas in self.camera_canvases:
            self.drag_data[canvas] = {"start_x": None, "start_y": None}  # 最初は None にして、タッチ時に初期化
            canvas.bind("<ButtonPress-1>", self.on_mouse_press)  # マウス＆タッチ共通
            canvas.bind("<B1-Motion>", self.on_mouse_drag)       # マウス＆タッチ共通
            canvas.bind("<ButtonRelease-1>", self.on_mouse_release)  # マウスリリース

    def on_mouse_press(self, event):
        # クリック＆タッチ時
        clicked_canvas = event.widget  
        self.drag_data[clicked_canvas]["start_x"] = event.x
        self.drag_data[clicked_canvas]["start_y"] = event.y

    def on_mouse_drag(self, event):
        # ドラッグ時
        dragged_canvas = event.widget

        # 最初のドラッグ時に初期位置を確実にセット
        if self.drag_data[dragged_canvas]["start_x"] is None or self.drag_data[dragged_canvas]["start_y"] is None:
            self.drag_data[dragged_canvas]["start_x"] = event.x
            self.drag_data[dragged_canvas]["start_y"] = event.y
            return  # 初回は dx, dy を計算せずにリターン

        # 移動量を計算
        dx = event.x - self.drag_data[dragged_canvas]["start_x"]
        dy = event.y - self.drag_data[dragged_canvas]["start_y"]

        # 画像を移動
        if dragged_canvas in self.image_ids:
            dragged_canvas.move(self.image_ids[dragged_canvas], dx, dy)

        # 新しい座標を記録
        self.drag_data[dragged_canvas]["start_x"] = event.x
        self.drag_data[dragged_canvas]["start_y"] = event.y

    def on_mouse_release(self, event):
        # リリース時にリセット
        released_canvas = event.widget
        self.drag_data[released_canvas]["start_x"] = None
        self.drag_data[released_canvas]["start_y"] = None



    def get_image_camera(self):
        while True:
            if self.camera_running:
                try:

                    # t0 = time.perf_counter()
                    ok = self.camera.Tis.Snap_image(0.1)
                    # t1 = time.perf_counter()

                    # print(f"Snap_image wait: {(t1 - t0) * 1000:.1f} ms")

                    if ok:
                        raw = self.camera.Tis.Get_image()

                        if raw is not None and len(raw.shape) == 2:
                            self.img = cv2.cvtColor(raw, cv2.COLOR_BayerRG2RGB)
                        else:
                            self.img = raw

                    # time.sleep(0.001) 

                except:
                    time.sleep(0.01)

            else:
                self.camera.Tis.sample = None
                self.camera.Tis.img_mat = None
                time.sleep(0.1)

    def get_size(self):
        try:
            value_x = self.value_x.get()  
            self.size_x = value_x 
        except (TclError, ValueError):  # 空欄や変換エラー時の処理
            self.size_x = 100
        
        try:
            value_y = self.value_y.get()  
            self.size_y = value_y 
        except (TclError, ValueError):  # 空欄や変換エラー時の処理
            self.size_y = 100

        self.size = (self.size_x,self.size_y)
        self.patchcore_detection.size = self.size


    # カメラ投影
    def updata_ui(self):
        now = time.perf_counter()

        # if hasattr(self, "_last_updata_ui_time"):
            # interval = (now - self._last_updata_ui_time) * 1000
            # print(f"updata_ui interval delay: {interval:.1f} ms")

        # self._last_updata_ui_time = now
        
        if self.running:

            self.update_resized_image()

            try:
                self.img_original = self.img.copy()

                # if hasattr(self, "img_time"):
                #     img_age = (time.perf_counter() - self.img_time) * 1000
                #     print(f"image age: {img_age:.1f} ms")

                # フィルタ適用処理

                self.processed_img_original = self.apply_filter(self.img_original)

                # クロップ処理
                if self.crop_mode == "ON":
                    try:
                        ((self.crop_x1, self.crop_y1), (self.crop_x2, self.crop_y2)) = self.crop_rectangle[0]

                        self.crop_x1, self.crop_x2 = min(self.crop_x1, self.crop_x2), max(self.crop_x1, self.crop_x2)
                        self.crop_y1, self.crop_y2 = min(self.crop_y1, self.crop_y2), max(self.crop_y1, self.crop_y2)
                    
                        self.re_coord_original()

                    except:
                        pass

                    
                    self.img_cropped_original = self.processed_img_original[self.re_y1_original:
                                                                            self.re_y2_original, self.re_x1_original:self.re_x2_original]

                else:
                    self.img_cropped_original = self.processed_img_original

                self.cropped_height_original, self.cropped_width_original = self.img_cropped_original.shape[:2]

                # マスク処理
                if self.mask_mode == "ON":

                    self.resize_mask_original()
                    self.img_masked_original = cv2.bitwise_and(
                        self.img_cropped_original, self.img_cropped_original, mask=self.mask_resized_original)

                else:
                    self.img_masked_original = self.img_cropped_original

                if self.mask_2_mode == "ON":

                    self.resize_mask_original_2()
                    self.img_masked_original_2 = cv2.bitwise_and(
                        self.img_masked_original, self.img_masked_original, mask=self.mask_resized_original_2)

                else:
                    self.img_masked_original_2 = self.img_masked_original

                # OpenCV → PIL → Tkinter 画像変換
                self.img_rgb_original = cv2.cvtColor(self.img_masked_original_2, cv2.COLOR_BGR2RGB)

                # 形式変換
                self.processed_img_format_original = self.transform_img_format(self.img_rgb_original)

                self.processed_pil_original = Image.fromarray(self.processed_img_format_original)
                ori_x = self.processed_pil_original.width
                ori_y = self.processed_pil_original.height
                ratio = self.x_cal / self.x_cam
                # print(ori_x)
                if self.crop_mode == "ON":
                    self.processed_pil = Image.fromarray(cv2.resize(self.processed_img_format_original, (int(
                        abs(self.re_x2_original - self.re_x1_original) * ratio), int(abs(self.re_y2_original - self.re_y1_original) * ratio))))
                    
                else:
                    self.processed_pil = Image.fromarray(cv2.resize(
                        self.processed_img_format_original, (int(ori_x * ratio), int(ori_y * ratio))))

                display_pil = self.processed_pil.copy()

                if self.center_switch:
                    draw = ImageDraw.Draw(display_pil)
                    cx, cy = self.processed_pil.width // 2, self.processed_pil.height // 2
                    draw.line((cx, 0, cx, self.processed_pil.height), fill="red", width=1)
                    draw.line((0, cy, self.processed_pil.width, cy), fill="red", width=1)
                    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline="red", width=1, fill="red")

                self.now_img = ImageTk.PhotoImage(display_pil)
                self.height_now = self.now_img.height()
                self.width_now = self.now_img.width()

                # テスト用画像との紐づけ
                self.processed_img_format_ready = np.array(self.processed_img_format_original)
                self.test_image = Image.fromarray(self.processed_img_format_ready)

                # キャンバスに描画
                if not hasattr(self, 'image_refs'):
                    self.image_refs = []

                self.image_refs.append(self.now_img)

                # リストの長さを制限（最新 10 枚まで）
                if len(self.image_refs) > 10:
                    self.image_refs.pop(0)

                if not hasattr(self, 'image_ids'):
                    self.image_ids = {}

                for canvas in self.camera_canvases:
                    x = canvas.winfo_width() // 2
                    y = canvas.winfo_height() // 2
                    # print(x, y)

                    if canvas not in self.image_ids:  # 初回描画
                        self.image_ids[canvas] = canvas.create_image(x, y, image=self.image_refs[-1], anchor="center")
                    else:  # 画像更新
                        canvas.itemconfig(self.image_ids[canvas], image=self.image_refs[-1])

            except Exception as e:
                print(e)

        self.root.after(30, self.updata_ui)





    # 写真保存
    def save_image(self):
        self.img_keep = self.processed_pil_original

        # 保存するファイルパス選択
        file_path = filedialog.asksaveasfilename(initialdir=self.last_save_img_path, defaultextension=".jpg", filetypes=[
                                                 ("JPEG files", "*.jpg"), ("PNG files", "*.png")])
        if file_path:
            self.last_save_img_path = os.path.dirname(file_path)
            self.img_keep.save(file_path)
            print(f"画像が保存されました: {file_path}")
        else:
            print("保存されませんでした。")




    # 判定画像保存
    def save_result_image(self):
        if self.result_map is not None:
            self.img_keep_result_ready = self.result_map
            self.img_keep_result_trans = self.transform_img_format(self.img_keep_result_ready)
            self.img_keep_result = Image.fromarray(self.img_keep_result_trans)
            file_path = filedialog.asksaveasfilename(initialdir=self.parent_dir,
                                                     defaultextension=".jpg", filetypes=[("JPEG files", "*.jpg"), ("PNG files", "*.png")])
            if file_path:  
                self.img_keep_result.save(file_path)
                print(f"画像が保存されました: {file_path}")
            else:
                print("保存されませんでした。")



    # 条件設定保存
    def save_conditions(self):

        settings = {
        "カメラ解像度(x,y)": self.camera.resolution_size,
        "gain": self.gain_var.get(),
        "exposure_time": self.exp_var.get(),
        "white_balance_red": self.red_var.get(),
        "white_balance_blue": self.blue_var.get(),
        "white_balance_green": self.green_var.get(),

        "division_number": int(self.div_number),
        "format_status": self.format_status,
        "kernel_scores": self.kernel_scores,
        "crop_mode": self.crop_mode,
        "crop_x1": getattr(self, "re_x1_original", 0),
        "crop_x2": getattr(self, "re_x2_original", 0),
        "crop_y1": getattr(self, "re_y1_original", 0),
        "crop_y2": getattr(self, "re_y2_original", 0),
        "mask_mode": self.mask_mode,
        "mask_2_mode": self.mask_2_mode,
        "size_x": self.x_cal,
        
        "t_high": self.t_high,
            "t_low": self.t_low,
            "t_area": self.t_area,
            "t_count": self.t_count,
        "t_prominence": getattr(self, "t_prominence", 0.0)
        }

        file_path = filedialog.asksaveasfilename(
            initialdir=self.parent_dir,
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json")],
            title="保存先とファイル名を選択",
            parent = self.root
        )

        if not file_path:
            return  # キャンセルされた場合は何もしない

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)

        if self.mask_mode == "ON":

            base = Path(file_path).with_suffix('')  # 拡張子なしパス
            mask_path = f"{base}_mask.png"
            cv2.imwrite(mask_path, self.mask_resized_original)

        if self.mask_2_mode == "ON":

            base = Path(file_path).with_suffix('')  # 拡張子なしパス
            mask_path = f"{base}_mask_2.png"
            cv2.imwrite(mask_path, self.mask_resized_original_2)



    # 条件設定読込
    def read_conditions(self):
        self.condition_file_path = filedialog.askopenfilename(
            initialdir=self.parent_dir,
            filetypes=[("JSON Files", "*.json")],
            title="読み込むJSONファイルを選択",
            parent=self.root
        )
        if not self.condition_file_path:
            return
        
        self.set_read_condition(self.condition_file_path)


    def set_read_condition(self,path):

        with open(path, "r", encoding="utf-8") as f:
            settings = json.load(f)

        gain = settings["gain"]
        exposure_time = settings["exposure_time"]
        white_balance_red = settings["white_balance_red"]
        white_balance_blue = settings["white_balance_blue"]
        white_balance_green = settings["white_balance_green"]

        self.gain_var.set(gain)
        self.exp_var.set(exposure_time)
        self.red_var.set(white_balance_red)
        self.blue_var.set(white_balance_blue)
        self.green_var.set(white_balance_green)
        self.apply_camera_settings()
        
        para = []
        para.append(gain)
        para.append(exposure_time)
        para.append(white_balance_red)
        para.append(white_balance_blue)
        para.append(white_balance_green)

        for entry, value in zip(self.entry_for_set, para):
            # print(f"entryに入れる値: {value}")
            entry.delete(0, tk.END)
            entry.insert(0, f"{value:.2f}")


        div_number = settings["division_number"]
        btn = getattr(self, f"btn_div_{div_number}")
        self.make_division(div_number, btn)



        self.format_status = settings["format_status"]

        if self.format_status == 1:
            self.hsv_btn.config(bg="chartreuse1")
        elif self.format_status == 2:
            self.gray_btn.config(bg="chartreuse1")




        kernel_scores = settings["kernel_scores"]

        vars = []
        vars.append(self.var_ero)
        vars.append(self.var_dil)
        vars.append(self.var_gau)
        vars.append(self.var_med)

        for var,kernel in zip(vars,kernel_scores):
            a = (int(kernel)+1)/2
            var.set(a)


        for score, var in zip(self.scale_scores,vars):
            score.configure(text=f"{(round(var.get()))*2-1}")



        self.crop_mode = settings["crop_mode"]
        self.re_x1_original = settings["crop_x1"]
        self.re_x2_original = settings["crop_x2"]
        self.re_y1_original = settings["crop_y1"]
        self.re_y2_original = settings["crop_y2"]
        self.mask_mode = settings["mask_mode"]
        self.mask_2_mode = settings["mask_2_mode"]
        self.crop_x = settings["size_x"]
        t_high = settings["t_high"]
        t_low = settings["t_low"]
        t_area = settings["t_area"]
        t_count = settings["t_count"]

        if self.mask_mode == "ON":
            base = Path(path).with_suffix('')  # 拡張子なしパス
            mask_path = f"{base}_mask.png"
            self.mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        if self.mask_2_mode == "ON":
            base = Path(path).with_suffix('')  # 拡張子なしパス
            mask_path = f"{base}_mask_2.png"
            self.mask_2 = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        self.spin_var_high.set(t_high)
        self.spin_var_low.set(t_low)
        self.spin_var_area.set(t_area)
        self.spin_var_count.set(t_count)



        self.btn_edit()




    def btn_edit(self):
        if self.crop_mode == "ON":
            self.crop_btn.configure(fg_color="chartreuse1")


        if self.mask_mode == "ON":
            self.mask_btn.configure(fg_color="chartreuse1")
            self.crop_btn['state'] = 'disabled'
            if self.mask_2_mode == "ON":
                self.circle_2_btn['state'] = 'disabled'
                self.circle_3_btn['state'] = 'disabled'
                self.rectangle_2_btn['state'] = 'disabled'
            

        if self.mask_2_mode == "ON":
            self.mask_btn_2.configure(fg_color="chartreuse1")
            self.crop_btn['state'] = 'disabled'
            if self.mask_mode == "ON":
                self.circle_2_btn['state'] = 'disabled'
                self.circle_3_btn['state'] = 'disabled'
                self.rectangle_2_btn['state'] = 'disabled'

    
    def end(self):

        if not self.loop_stop:
            messagebox.showwarning("警告", "先に検査を停止してください")
            return

        
        def safe_grab(win):
            def _grab():
                if win.winfo_exists() and win.winfo_viewable():
                    try:
                        win.grab_set()
                        win.focus_force()
                    except Exception:
                        pass
            win.after(100, _grab)

        popup = ctk.CTkToplevel(self.root)
        popup.title("終了メニュー")
        w, h = 420, 200

        # 画面中央に配置
        screen_w = popup.winfo_screenwidth()
        screen_h = popup.winfo_screenheight()
        x = (screen_w - w) // 2
        y = (screen_h - h) // 2
        popup.geometry(f"{w}x{h}+{x}+{y}")
        popup.resizable(False, False)
        popup.attributes("-topmost", True)
        popup.transient(self.root)

        label = ctk.CTkLabel(
            popup,
            text="終了方法を選択してください",
            font=("Arial", 24, "bold")
        )
        label.pack(pady=(35, 25))

        btn_frame = ctk.CTkFrame(popup, fg_color="transparent")
        btn_frame.pack(pady=10)

        def shutdown_confirm():
            popup.destroy()

            confirm = ctk.CTkToplevel(self.root)
            confirm.title("確認")
            confirm.geometry(f"{w}x{h}+{x}+{y}")
            confirm.resizable(False, False)
            confirm.attributes("-topmost", True)
            confirm.transient(self.root)

            msg = ctk.CTkLabel(
                confirm,
                text="PCをシャットダウンしますか？",
                font=("Arial", 24, "bold")
            )
            msg.pack(pady=(40, 30))

            confirm_btn_frame = ctk.CTkFrame(confirm, fg_color="transparent")
            confirm_btn_frame.pack(pady=10)

            def do_shutdown():
                confirm.destroy()
                subprocess.run(["systemctl", "poweroff"])

            yes_btn = ctk.CTkButton(
                confirm_btn_frame,
                text="はい",
                width=140,
                height=45,
                fg_color="#D9534F",
                hover_color="#C9302C",
                text_color="white",
                corner_radius=6,
                font=("Arial", 15, "bold"),
                command=do_shutdown
            )
            yes_btn.grid(row=0, column=0, padx=15)

            cancel_btn = ctk.CTkButton(
                confirm_btn_frame,
                text="キャンセル",
                width=140,
                height=45,
                fg_color="#D3D3D3",
                hover_color="#A9A9A9",
                border_color="#9C9C9C",
                border_width=1,
                text_color="black",
                corner_radius=6,
                font=("Arial", 15, "bold"),
                command=confirm.destroy
            )
            cancel_btn.grid(row=0, column=1, padx=15)

            safe_grab(confirm)

        def app_exit():
            popup.destroy()
            self.end_app()

        shutdown_btn = ctk.CTkButton(
            btn_frame,
            text="シャットダウン",
            width=160,
            height=50,
            fg_color="#DB403B",
            hover_color="#E82A23",
            text_color="white",
            corner_radius=6,
            font=("Arial", 15, "bold"),
            command=shutdown_confirm
        )
        shutdown_btn.grid(row=0, column=0, padx=15)

        app_exit_btn = ctk.CTkButton(
            btn_frame,
            text="アプリ終了",
            width=160,
            height=50,
            fg_color="#D3D3D3",
            hover_color="#A9A9A9",
            border_color="#9C9C9C",
            border_width=1,
            text_color="black",
            corner_radius=6,
            font=("Arial", 15, "bold"),
            command=app_exit
        )
        app_exit_btn.grid(row=0, column=1, padx=15)

        safe_grab(popup)

    def end_app(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True

        self.running = False
        self.camera_running = False

        # calcポップアップを先に閉じる
        try:
            if hasattr(self, "calc") and self.calc is not None:
                self.calc.close()
                self.calc = None
        except Exception as e:
            print(f"calc close error: {e}")

        # カメラ停止
        try:
            self.camera.cleanup()
        except Exception as e:
            print(f"camera cleanup error: {e}")

        # root終了
        try:
            self.root.after_idle(self._destroy_root_safely)
        except Exception:
            self._destroy_root_safely()


    def _destroy_root_safely(self):
        try:
            if self.root.winfo_exists():
                self.root.quit()
                self.root.destroy()
        except Exception as e:
            print(f"root destroy error: {e}")


    def lock_password(self):
        if self.password_unlocked:
            self.btn_lock_password.configure(image=self.icon_lock_tk, text="ロック中")
            messagebox.showinfo("ロック", "パスワードを有効にしました")

            self.password_unlocked = False



# =====================================================================================================================================================================================
# =====================================================================================================================================================================================
# =====================================================================================================================================================================================
# =====================================================================================================================================================================================






    def create_inspection_ui(self):
        self.chart_data = {}
        self.loop_stop = True
        self.flow_filename = None

        
        self._flow_thread = None
        self._flow_running = False          # いま実行中か？
        self._stop_event = threading.Event()# 停止要求フラグ


        self.i = 0
        self.j = 0

        self.connect = False

        style = ttk.Style()
        style.configure("inspection_setting_frame.TLabelframe.Label", background="#EBEBEB",font=("Arial",13,"bold"))  
        style.configure("inspection_setting_frame.TLabelframe", background="#EBEBEB") 

        self.inspection_tab.grid_columnconfigure(0,weight=1)
        # 試験条件設定
        self.inspection_setting_frame = ttk.LabelFrame(self.inspection_tab,text="条件設定",style="inspection_setting_frame.TLabelframe")
        self.inspection_setting_frame.grid(row=0, column=0, pady=10, padx=20, sticky="we")
        self.inspection_setting_frame.grid_columnconfigure(0,weight=1)
        self.inspection_setting_frame.grid_columnconfigure(1,weight=1)



        self.make_setting_ui_btn = ctk.CTkButton(self.inspection_setting_frame, text="各種設定",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",18,"bold"),height=45,
                   command=self.make_setting_ui)
        self.make_setting_ui_btn.grid(row=0,column=0,columnspan=2,padx=10,pady=5,sticky="ew")







        # セット記憶、読み出し
        self.all_set_frame = ctk.CTkFrame(self.inspection_setting_frame,fg_color="#d3d3d3",
                                       border_color = "#9C9C9C",
                                       border_width=1,
                                       corner_radius=3)
        self.all_set_frame.grid(row=1,column=0,columnspan=2,padx=5,pady=3,sticky="we")
        self.all_set_frame.grid_columnconfigure(0,weight=1)
        self.all_set_frame.grid_columnconfigure(1,weight=1)



        self.read_all_set_btn = ctk.CTkButton(self.all_set_frame, text="セット読込",fg_color="#EBEBEB",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),
                   image=self.icon_read_all_set_tk,compound="left",command=self.read_all_set)
        self.read_all_set_btn.grid(row=0,column=0,columnspan=2,padx=5,pady=5, sticky="ew")





        # 試験
        self.inspection_frame = ttk.LabelFrame(self.inspection_tab,text="試験",style="inspection_setting_frame.TLabelframe")
        self.inspection_frame.grid(row=1, column=0, padx=20, sticky="we")
        self.inspection_frame.grid_columnconfigure(0,weight=1)
        self.inspection_frame.grid_columnconfigure(1,weight=1)



        # 試験条件ラベル
        self.filename_label = tk.Label(self.inspection_frame, text="フロー設定：未設定",fg="#E82A23", bg="#EBEBEB",font=("Arial",11))
        self.filename_label.grid(row=0,column=0,columnspan=2,padx=10,pady=1)

        self.upload_chek_label = []
        for i in range(num):
            upload_chek_label = tk.Label(self.inspection_frame, text=f"学習データ_{i+1}：未選択",fg="#E82A23", bg="#EBEBEB",font=("Arial",11))
            upload_chek_label.grid(row=i+1,column=0,columnspan=2,padx=10,pady=1)
            self.upload_chek_label.append(upload_chek_label)

        self.set_label = tk.Label(self.inspection_frame, text="セット名：未選択", fg="#E82A23", bg="#EBEBEB", font=("Arial", 15))
        self.set_label.grid(row=6, column=0, columnspan=2, padx=10, pady=2)

        # self.btn_start_inspection = tk.Button(self.inspection_frame, text="実行",relief="raised",bg=self.btn_color_1,bd=2,width=120,height=75,font=("Arial",22,"bold"),
        #           image=self.icon_start_tk,compound="left", command=self.run_chart)
        self.btn_start_inspection = ctk.CTkButton(self.inspection_frame, text="実行",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",25,"bold"),
                  image=self.icon_start_tk,compound="left", command=self.run_chart)
        self.btn_start_inspection.grid(row=num+2,column=0,pady=5,padx=10)
        
        self.btn_stop_inspection = ctk.CTkButton(self.inspection_frame, text="停止",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",25,"bold"),
                  image=self.icon_stop_tk,compound="left", command=self.stop_loop)
        self.btn_stop_inspection.grid(row=num+2,column=1,pady=5,padx=10)
        self.btn_stop_inspection.configure(state="disabled")



        # 判定結果表示用ラベル
        self.result_inspection = None
        self.result_inspection_1 = [None]*3
        self.result_inspection_2 = [None]*2



        self.result_label_inspection_frame = ctk.CTkFrame(self.inspection_tab,fg_color="#EBEBEB")
        self.result_label_inspection_frame.grid(row=3, column=0, pady=20)
        self.result_label_inspection_frame.grid_columnconfigure(0,weight=1)
        self.result_label_inspection_frame.grid_columnconfigure(1,weight=1)



        self.result_label_inspection_1_title = ctk.CTkLabel(self.result_label_inspection_frame,text="工程１：",
                                                    fg_color="#EBEBEB",
                                                    font=("Arial", 40),width=150,
                                                    )
        self.result_label_inspection_1_title.grid(row=0, column=0, pady=5)
        self.result_label_inspection_2_title = ctk.CTkLabel(self.result_label_inspection_frame,text="工程２：",
                                                    fg_color="#EBEBEB",
                                                    font=("Arial", 40),width=150,
                                                    )
        self.result_label_inspection_2_title.grid(row=1, column=0, pady=5)
        # self.result_label_inspection_title = ctk.CTkLabel(self.result_label_inspection_frame,text="全体：",
        #                                             fg_color="#EBEBEB",
        #                                             font=("Arial", 60),width=150,
        #                                             )
        # self.result_label_inspection_title.grid(row=2, column=0, pady=5)

        self.result_label_inspection_1 = ctk.CTkLabel(self.result_label_inspection_frame,text="ー",
                                                    fg_color="#EBEBEB",
                                                    font=("Arial", 40),width=150,
                                                    )
        self.result_label_inspection_1.grid(row=0, column=1, pady=5)
        self.result_label_inspection_2 = ctk.CTkLabel(self.result_label_inspection_frame,text="ー",
                                                    fg_color="#EBEBEB",
                                                    font=("Arial", 40),width=150,
                                                    )
        self.result_label_inspection_2.grid(row=1, column=1, pady=5)
        self.result_label_inspection = ctk.CTkLabel(self.result_label_inspection_frame,text="ー",
                                                    fg_color="#EBEBEB",
                                                    font=("Arial", 60),width=150,
                                                    )
        self.result_label_inspection.grid(row=2, column=0, columnspan = 2, pady=10)



        self.count_frame = ctk.CTkFrame(self.inspection_tab,fg_color="#EBEBEB")
        self.count_frame.grid(row=4, column=0, pady=15)
        self.count_frame.grid_columnconfigure(0,weight=1)
        self.count_frame.grid_columnconfigure(1,weight=1)



        self.ng_label = tk.Label(self.count_frame,text="NG数：" ,fg="#E82A23",bg="#EBEBEB",font=("Arial",30,"bold"))
        self.ng_label.grid(row=0,column=0,pady=2,sticky="e")
        self.ng_count_label = tk.Label(self.count_frame,text="0" ,fg="#E82A23",bg="#EBEBEB",font=("Arial",30,"bold"))
        self.ng_count_label.grid(row=0,column=1,pady=2,sticky="w")

        self.ok_label = tk.Label(self.count_frame,text="OK数：" ,fg="#499827",bg="#EBEBEB",font=("Arial",30,"bold"))
        self.ok_label.grid(row=1,column=0,pady=2,sticky="e")
        self.ok_count_label = tk.Label(self.count_frame,text="0" ,fg="#499827",bg="#EBEBEB",font=("Arial",30,"bold"))
        self.ok_count_label.grid(row=1,column=1,pady=2,sticky="w")

        self.reset_count_btn = ctk.CTkButton(self.count_frame,text="カウントリセット",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,height=35,
                          font=("Arial",16),command=self.reset_count)
        self.reset_count_btn.grid(row=2,column=0,columnspan=2,pady=8)



        self.action_methods = {
            "フォルダ作成": self.ready_inspection,
            "ダイカスト用フォルダ作成": self.make_folder_diecast,
            "AC接続確認": self.check_AC,
            "MLC接続": self.open_linecamera_mono,
            "CLC接続": self.open_linecamera_color,
            "ファイル名決定": self.decide_filename,

            "画像収集モード": self.save_image_mode_tri,

            "LCキャプチャ": self.start_capture_linecamera, 

            "MLC切断": self.close_linecamera_mono,
            "CLC切断": self.close_linecamera_color,

            "内面検査準備": self.ready_for_diecast_inside,

            "セット待機": self.set_work,

            "PLC接続": self.connect_PLC,
            "検査準備確認": self.check_ready,
            "PLC検査トリガー待機": self.read_PLC_trigger,
            "PLC通信終了": self.close_PLC,
            "ダミーノード": self.do_nothing,
        }


        # スピンボックスに紐づけ
        self.spinbox_t_high.bind("<Button-1>", self.open_pad)
        self.spinbox_t_low.bind("<Button-1>", self.open_pad)
        self.spinbox_area.bind("<Button-1>", self.open_pad)
        self.spinbox_number.bind("<Button-1>", self.open_pad)


    def make_setting_ui(self):
        if not self.password_unlocked:
            password = simpledialog.askstring(
                "パスワード",
                "設定を変更するにはパスワードが必要です",
                show="*",
                parent=self.root
            )
            if password != "0000":
                messagebox.showerror("エラー", "パスワードが間違っています", parent=self.root)
                return

            self.btn_lock_password.configure(image=self.icon_unlock_tk, text="ロック解除中")
            self.password_unlocked = True

        if self.setting is None:
            self.setting = Setting(self.root, self)
            if hasattr(self, "threshold_values"):
                self.setting.apply_threshold_values_all(self.threshold_values)
                
        else:
            self.setting.setting_ui.deiconify()



    def open_pad(self,event):
        widget = event.widget
        width = widget.winfo_width()
        height = widget.winfo_height()

        if event.x < width - 30:
            Pad(widget.master, widget)

    def detail_set_inspection(self):
        self.read_conditions()
        

    def open_chart(self):
        Chart(self.root,self.chart_ready, self.chart_data.copy(), self.flow_filename ,auto = False)

    def chart_ready(self, nodes, filename=None):
        self.chart_data = nodes
        self.flow_filename = filename
        chart_name = os.path.basename(filename) if filename else "未保存データ"
        self.filename_label.config(text=f"フロー設定：{chart_name}",fg="blue")

    def train_upload_inspection(self,n):
        
        if not self.patchcore_detection.load_already_trained(n):
            return
        if n == 0:
            self.clear_list()
            self.add_images_to_list(self.patchcore_detection.trained_img_paths)
            self.upload_status.config(text="アップロード完了",fg="blue")
            self.study_status.config(text="アップロード完了",fg="blue")
            self.set_size_entry()

        tarain_data_name = os.path.basename(self.patchcore_detection.train_folder_selected[n]) 
        if self.patchcore_detection.train_folder_selected[n]:
            self.upload_chek_label[n].config(text=f"学習データ_{n}：{tarain_data_name}",fg="blue")

        else:
            "未保存データ"


    def write_all_set(self):

        temp_dir = None

        if self.flow_filename:
            self.file_flow = self.flow_filename
        else:
            self.file_flow = None


        if self.condition_file_path:
            self.file_condition = self.condition_file_path
        else:
            self.file_condition = None

        self.dir_traindata =[None]*num

        for i in range(num):
            try:
                if self.patchcore_detection.train_folder_selected[i]:
                    self.dir_traindata[i] = self.patchcore_detection.train_folder_selected[i]
                else:
                    self.dir_traindata[i] = None
            except:
                pass

        try:
            set_dir = simpledialog.askstring("セット名", "セット名を入力してください：", parent=self.root)
            if not set_dir:
                return
            self.set_name = set_dir
            self.set_label.config(text=f"セット名：{self.set_name}", fg="blue")

            parent_dir = self.set_path
            if not parent_dir:
                print("セットパスが存在しません")
                return

            out_dir = parent_dir / set_dir
            # 既に同名フォルダがあれば確認してから上書き
            if out_dir.exists():
                ret = messagebox.askyesno(
                    "上書き確認",
                    f"同名のセットフォルダが既にあります。\n上書きしますか？\n\n{out_dir}"
                )
                if not ret:
                    return

                # ========= 退避 =========
                temp_dir = Path(tempfile.mkdtemp())

                if self.flow_filename and Path(self.flow_filename).exists():
                    backup_flow = temp_dir / Path(self.flow_filename).name

                    shutil.copy2(
                        self.flow_filename,
                        backup_flow
                    )

                    self.file_flow = backup_flow

                if self.condition_file_path and Path(self.condition_file_path).exists():

                    backup_cond = temp_dir / Path(self.condition_file_path).name

                    shutil.copy2(
                        self.condition_file_path,
                        backup_cond
                    )

                    self.file_condition = backup_cond

                for i in range(num):
                    try:
                        src = self.dir_traindata[i]

                        if src and Path(src).exists():

                            backup_train = temp_dir / Path(src).name

                            shutil.copytree(
                                src,
                                backup_train
                            )

                            self.dir_traindata[i] = backup_train 
                    except Exception as e:
                        print(e)

                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=False)

            manifest_items = []

            # flow（元ファイル名で保存）
            if self.file_flow and Path(self.file_flow).is_file():
                src = Path(self.file_flow)
                if not src.exists() and temp_dir:
                     src = temp_dir / src.name    
                if src.exists():
                    dst = out_dir / src.name  # 元名で保存
                    shutil.copy2(src, dst)
                    manifest_items.append({
                        "role": "flow",
                        "path": src.name,        # 保存した実ファイル名
                        "mode": "copy",
                        "original": str(src)
                    })


            # condition（元ファイル名で保存）
            if self.file_condition and Path(self.file_condition).is_file():
                src = Path(self.file_condition)
                if not src.exists() and temp_dir:
                     src = temp_dir / src.name    
                if src.exists():
                    dst = out_dir / src.name
                    shutil.copy2(src, dst)
                    manifest_items.append({
                        "role": "condition",
                        "path": src.name,
                        "mode": "copy",
                        "original": str(src)
                    })
                    # マスクコピー
                    png_path = src.with_name(src.stem + "_mask.png")
                    if png_path.exists():
                        shutil.copy2(png_path, out_dir / png_path.name)


            # traindata（元フォルダ名で保存）
            for i in range(num):
                try:
                    if self.dir_traindata[i] and Path(self.dir_traindata[i]).is_dir():
                        src = Path(self.dir_traindata[i])
                        if not src.exists() and temp_dir:
                            src = temp_dir / src.name    
                        if src.exists():
                            dst = out_dir / src.name  # 元フォルダ名で保存
                            shutil.copytree(src, dst)
                            manifest_items.append({
                                "role": f"traindata_{i+1}",
                                "path": src.name,       # 保存した実フォルダ名
                                "mode": "copytree",
                                "original": str(src)
                            })
                except:
                    pass

            frame_name_labels = [name_var.get() for name_var in self.setting.inspection_name_vars]
            manifest_items.append({
                "role": "labels",
                "frame_name_labels": frame_name_labels,   # リストそのまま保存
            })

            values = [[var.get() for var in row] for row in self.setting.inspection_var]
            manifest_items.append({
                "role": "thresholds",
                "values": values,   # 2次元リストそのまま保存
            })

            if not manifest_items:
                messagebox.showwarning("注意", "保存できる項目がありません")
                out_dir.rmdir()
                return

            (out_dir / "manifest.json").write_text(
                json.dumps({"version": 1, "items": manifest_items}, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            messagebox.showinfo("完了", f"保存しました：\n{out_dir}")

        except FileExistsError:
            messagebox.showerror("エラー", "同名のセットフォルダが既に存在します。別名を指定してください。")
        except Exception as e:
            messagebox.showerror("エラー", f"保存に失敗：{e}")

    def open_set_select_popup(self):
        base_dir = self.parent_dir / "set"

        if not base_dir.exists():
            messagebox.showerror("エラー", f"setフォルダが見つかりません\n{base_dir}")
            return

        # setフォルダ直下のフォルダだけ取得
        set_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir()])

        if not set_dirs:
            messagebox.showinfo("情報", "読み込めるセットフォルダがありません")
            return

        win = tk.Toplevel(self.root)
        win.title("読み込むセットを選択")
        win.geometry("500x500")
        win.transient(self.root)
        win.update_idletasks()
        # win.grab_set()

        tk.Label(
            win,
            text="読み込むセットを選択してください",
            font=("", 18, "bold")
        ).pack(pady=15)

        # スクロール用
        canvas = tk.Canvas(win)
        scrollbar = tk.Scrollbar(win, orient="vertical", command=canvas.yview)
        frame = ctk.CTkFrame(canvas)

        frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True, padx=(15, 0), pady=10)
        scrollbar.pack(side="right", fill="y", pady=10)

        for set_dir in set_dirs:
            btn = ctk.CTkButton(
                frame,
                text=set_dir.name,
                font=("", 17, "bold"),
                width=360,
                height=50,
                command=lambda p=set_dir, w=win: self.load_set_from_dir(p, w)
            )
            btn.pack(pady=6, padx=10, fill="x")


    def load_set_from_dir(self, set_dir, win=None):
        set_dir = Path(set_dir)

        if not set_dir.exists() or not set_dir.is_dir():
            messagebox.showerror("エラー", "セットフォルダが存在しません")
            return
        self.set_name = set_dir.name

        mf_path = set_dir / "manifest.json"

        if not mf_path.is_file():
            messagebox.showerror("エラー", "manifest.json が見つかりません")
            return

        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
        except Exception as e:
            messagebox.showerror("エラー", f"manifest.json の読み込みに失敗しました\n{e}")
            return

        self.set_name = set_dir.name
        items = {item["role"]: item for item in mf.get("items", [])}

        # 初期化
        self.path_flow = None
        self.path_condition = None

        self.path_traindata = [None]*num

        if "flow" in items:
            p = set_dir / items["flow"]["path"]   
            if p.exists():
                self.path_flow = p.resolve()
                self.flow_filename = self.path_flow
                print(self.flow_filename)

        if "condition" in items:
            p = set_dir / items["condition"]["path"]
            if p.exists():
                self.path_condition = p.resolve()
                self.condition_file_path = self.path_condition

        print("========== SAVE ==========")
        print("flow_filename =", self.flow_filename)
        print("condition_file_path =", self.condition_file_path)


        self.dir_traindata =[None]*num
        for i in range(num):
            try:
                if f"traindata_{i+1}" in items:
                    p = set_dir / items[f"traindata_{i+1}"]["path"]
                    if p.exists():
                        self.path_traindata[i] = p.resolve()
                        self.dir_traindata[i] = self.path_traindata[i]
                        self.patchcore_detection.train_folder_selected[i] = str(self.path_traindata[i])
            except KeyError as e:
                print(f"[KEYERR] traindata_{i+1}: {e}")

        self.chart_data = None
        Chart(self.root, self.chart_ready, self.chart_data, filename=self.path_flow ,auto=True)

        self.frame_name_labels = None
        if "labels" in items:
            self.frame_name_labels = items["labels"]["frame_name_labels"]
            if hasattr(self, "frame_name_labels"):
                self.setting.apply_frame_name_labels(self.frame_name_labels)

        self.threshold_values = None
        if "thresholds" in items:
            self.threshold_values = items["thresholds"]["values"]
            # self.setting = Setting(self.root, self)
            if hasattr(self, "threshold_values"):
                self.setting.apply_threshold_values_all(self.threshold_values)
                # self.setting.on_close()
            #     self.setting.inspection_var = self.threshold_values


        for i in range(num):
            try:
                if f"traindata_{i+1}" in items:
                    if self.patchcore_detection.load_already_trained(i,self.path_traindata[i]):
                        if i == 0:
                            self.clear_list()
                            self.add_images_to_list(self.patchcore_detection.trained_img_paths)
                            self.upload_status.config(text="アップロード完了", fg="blue")
                            self.study_status.config(text="アップロード完了", fg="blue")
                            self.set_size_entry()
                            
                        tarain_data_name = os.path.basename(self.patchcore_detection.train_folder_selected[i])
                        self.upload_chek_label[i].config(text=f"学習データ_{i+1}：{tarain_data_name}", fg="blue")
                else:
                    self.upload_chek_label[i].config(text=f"学習データ_{i+1}：ー", fg="black")
            except:
                pass

        if self.path_condition:
            self.set_read_condition(self.path_condition)
        
        self.set_label.config(text=f"セット名：{self.set_name}", fg="blue")

        if win is not None and win.winfo_exists():
            win.destroy()
            

    def read_all_set(self):
        print("reset")
        self.reset_count()
        self.result_label_inspection.configure(text="ー",fg_color="#EBEBEB",)
        self.result_ids = {}
        for canvas in self.result_canvases:
            canvas.delete("all")

        for i in range(6):
            self.each_result_labels[i+1].config(text="",bg="black")
            self.set_result_label(self.each_result_labels[i+1],False)  
            
        try:
            self.open_set_select_popup()
 
        except Exception as e:
            messagebox.showerror("エラー", f"読込に失敗：{e}")


    

    def run_chart(self):
        print(self.result_canvases)
        # --- 変更点: 再入禁止（保険） ---
        if getattr(self, "_flow_running", False): 
            print("既に検査中 → 新規起動しない")
            return


        if not self.chart_data:
            messagebox.showwarning("警告", "フローチャートを設定してください")
            return
        

        if not self.validate_loops():
            return
    
        self._stop_event.clear()
        self.loop_stop = False
        self._flow_running = True

        self.btn_start_inspection.configure(fg_color="chartreuse1",state="disabled" )
        self.btn_stop_inspection.configure(state="normal" )
        self._flow_thread = threading.Thread(target=self.execute_flow, daemon=True)
        self._flow_thread.start()

    # =========================
    # 実行本体（親スレッド内）
    # =========================
    def execute_flow(self):

        loop_start_id = self.find_loop_start()
        loop_nodes_set = set(self.find_all_loop_nodes(loop_start_id))

        def execute_node(node_id, prelude=False):
            # これは「強制停止」専用
            if self._stop_event.is_set():
                return

            node = self.chart_data[node_id]

            print(f"実行中: ID:{node.id} - {node.action}")

            action_func = self.action_methods.get(node.action)
            if action_func:
                try:
                    action_func()
                except Exception as e:
                    print(f"アクション例外: {e}")
                    self._stop_event.set()
                    return
            else:
                print(f"対応する処理が未定義: {node.action}")

            if self._stop_event.is_set():
                return

            child_ids = []
            for child_id in node.children:
                if self._stop_event.is_set():
                    return

                # 前処理フェーズではループ領域に入らない
                if prelude and (child_id in loop_nodes_set or self.chart_data[child_id].is_loop_start):
                    continue

                # ループ終了ノードに来たとき、
                # loop_stop=False なら子へ進まず1周終了
                # loop_stop=True なら子へ進んで後続処理を流す
                if (not prelude) and node.is_loop_end and (not self.loop_stop):
                    continue

                child_ids.append(child_id)

            threads = []
            for cid in child_ids:
                t = threading.Thread(target=execute_node, args=(cid, prelude), daemon=True)
                t.start()
                threads.append(t)

            for t in threads:
                t.join()
                if self._stop_event.is_set():
                    return

        try:
            # 1) 前処理
            for node in self.chart_data.values():
                if self._stop_event.is_set():
                    break
                if node.parent_id is None:
                    execute_node(node.id, prelude=True)

            # 2) ループ本体
            while not self._stop_event.is_set():
                execute_node(loop_start_id, prelude=False)

                # loop_stop が立ったら「再突入しない」
                if self.loop_stop:
                    break

        finally:
            self._flow_running = False
            try:
                self.root.after(0, lambda: (
                    self.btn_start_inspection.configure(fg_color="#D3D3D3", state="normal"),
                    self.btn_stop_inspection.configure(state="disabled")
                ))
                print("検査終了")
            except Exception:
                pass


    def find_loop_start(self):
        for node in self.chart_data.values():
            if node.is_loop_start:
                return node.id
    
    def find_all_loop_nodes(self, start_id):
        visited = set()

        def dfs(nid):
            if nid in visited:
                return
            visited.add(nid)
            node = self.chart_data[nid]
            if node.is_loop_end:
                return  # ★ ループ終端で探索打ち切る
            for child_id in node.children:
                dfs(child_id)

        dfs(start_id)
        return visited
    

    def stop_loop(self):
        self.loop_stop = True
        print("終了します")

        try:
            self.close_PLC()
        except Exception as e:
            print(e)

        self.save_image_mode = False
        self.root.after(0, lambda: self.result_label_inspection_1.configure(text="ー", fg_color="#EBEBEB", text_color="black"))
        self.root.after(0, lambda: self.result_label_inspection_2.configure(text="ー", fg_color="#EBEBEB", text_color="black"))
        self.root.after(0, lambda: self.result_label_inspection.configure(text="ー", fg_color="#EBEBEB", text_color="black"))


        def _wait_end():
            t = getattr(self, "_flow_thread", None)
            if t and t.is_alive():
                self.root.after(50, _wait_end)
            else:
                self._flow_running = False
                self._flow_thread = None
                self.btn_start_inspection.configure(fg_color="#D3D3D3", state="normal")
                self.btn_stop_inspection.configure(state="disabled")
                self._stop_event.clear()

        _wait_end()

        self.result_label_inspection.configure(text="ー",fg_color="#EBEBEB",)
        self.result_ids = {}
        for canvas in self.result_canvases:
            canvas.delete("all")

        for i in range(6):
            self.each_result_labels[i+1].config(text="",bg="black")
            self.set_result_label(self.each_result_labels[i+1],False)



    

    def reset_count(self):
        self.i = 0
        self.j = 0
        self.ng_count_label.config(text=f"{self.i}")
        self.ok_count_label.config(text=f"{self.j}")



    def validate_loops(self):
        has_start = any(n.is_loop_start for n in self.chart_data.values())
        has_end = any(n.is_loop_end for n in self.chart_data.values())
        if has_start != has_end:
            messagebox.showerror("ループエラー", "ループ開始と終了が両方存在している必要があります")
            return False
        return True

    def save_image_mode_tri(self):
        self.save_image_mode = True

    def ready_inspection(self):
        self.root.after(0, self.make_ready_ui)

        if self.save_image_mode:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            timestamp_folder_path = self.img_folder_path / timestamp
            os.makedirs(timestamp_folder_path, exist_ok=True)
            self.result_data_save_path = timestamp_folder_path
            self.sample_number = 0
            return


        try:
        
            # set_name 決定
            if not getattr(self, "set_name", None):
                set_name = "no_set"
            else:
                set_name = self.set_name

            base_path = Path(self.result_path) / set_name

            # UI選択結果を受け取る
            result = {}
            event = threading.Event()

            def ask_on_main_thread():
                try:
                    selected_path = self.ask_save_folder_popup(base_path)
                    result["path"] = selected_path
                except Exception as e:
                    result["error"] = e
                finally:
                    event.set()

            # Tkinter UIはメインスレッドで実行
            self.root.after(0, ask_on_main_thread)

            # 選択が終わるまで待つ
            event.wait()

            if "error" in result:
                raise result["error"]

            selected_path = result.get("path")

            # キャンセルされた場合
            if selected_path is None:
                self.stop_loop()
                return

            self.result_data_save_path = selected_path

            # 新規フォルダか既存フォルダかで sample_number を決める
            origin_path = self.result_data_save_path / "CLC" / "origin"

            if origin_path.exists():
                self.sample_number = self.get_max_sample_number(origin_path)
            else:
                self.sample_number = 0

            print("保存先:", self.result_data_save_path)
            print("開始番号:", self.sample_number)

        except Exception as e:
            print(e)
            self.stop_loop()

    def ask_save_folder_popup(self, base_path):
        """
        戻り値:
            Path : 選択された保存先フォルダ
            None : キャンセル
        """

        base_path = Path(base_path)
        result = {"path": None}

        win = ctk.CTkToplevel(self.root)
        win.title("保存フォルダ選択")
        win.geometry("700x400")
        win.update_idletasks()
        win.grab_set()
        win.focus_set()

        ctk.CTkLabel(
            win,
            text="画像の保存先を選択してください",
            font=("Arial", 28)
        ).pack(pady=35)

        btn_frame = ctk.CTkFrame(win, fg_color="transparent")
        btn_frame.pack(pady=30)

        def select_new():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            timestamp_folder_path = base_path / timestamp
            os.makedirs(timestamp_folder_path, exist_ok=True)

            result["path"] = timestamp_folder_path
            win.destroy()

        def select_existing():
            win.destroy()
            result["path"] = self.ask_existing_folder_popup(base_path)

        def cancel():
            result["path"] = None
            win.destroy()

        ctk.CTkButton(
            btn_frame,
            text="新規で作る",
            font=("Arial", 26),
            width=220,
            height=90,
            command=select_new
        ).pack(side="left", padx=25)

        ctk.CTkButton(
            btn_frame,
            text="既存を使う",
            font=("Arial", 26),
            width=220,
            height=90,
            command=select_existing
        ).pack(side="left", padx=25)

        ctk.CTkButton(
            win,
            text="キャンセル",
            font=("Arial", 20),
            width=220,
            height=60,
            command=cancel
        ).pack(pady=20)

        win.wait_window()
        return result["path"]
    
    def ask_existing_folder_popup(self, base_path):
        """
        base_path 配下のフォルダをボタンで選択する
        """

        base_path = Path(base_path)
        result = {"path": None}

        if not base_path.exists():
            os.makedirs(base_path, exist_ok=True)

        folders = [
            p for p in base_path.iterdir()
            if p.is_dir()
        ]

        # 新しい名前順
        folders.sort(key=lambda p: p.name, reverse=True)

        win = ctk.CTkToplevel(self.root)
        win.title("既存フォルダ選択")
        win.geometry("800x600")
        win.update_idletasks()
        win.grab_set()
        win.focus_set()

        ctk.CTkLabel(
            win,
            text="追加するフォルダを選択してください",
            font=("Arial", 26)
        ).pack(pady=20)

        if not folders:
            ctk.CTkLabel(
                win,
                text="既存フォルダがありません",
                font=("Arial", 24),
                text_color="#E82A23"
            ).pack(pady=40)

            def close():
                result["path"] = None
                win.destroy()

            ctk.CTkButton(
                win,
                text="閉じる",
                font=("Arial", 22),
                width=220,
                height=60,
                command=close
            ).pack(pady=30)

            win.wait_window()
            return result["path"]

        scroll_frame = ctk.CTkScrollableFrame(
            win,
            width=700,
            height=380
        )
        scroll_frame.pack(fill="both", expand=True, padx=30, pady=10)

        def select_folder(path):
            result["path"] = path
            win.destroy()

        for folder in folders:
            ctk.CTkButton(
                scroll_frame,
                text=folder.name,
                font=("Arial", 22),
                width=500,
                height=60,
                command=lambda p=folder: select_folder(p)
            ).pack(pady=8)

        ctk.CTkButton(
            scroll_frame,
            text="キャンセル",
            font=("Arial", 20),
            width=300,
            height=55,
            command=lambda: (result.update({"path": None}), win.destroy())
        ).pack(pady=20)

        win.wait_window()
        return result["path"]


    def get_max_sample_number(self, origin_path):
        """
        origin_path 内のファイル名から数字を探して最大値を返す
        """

        max_num = 0

        for file in origin_path.iterdir():
            if not file.is_file():
                continue

            # 拡張子を除いた名前
            stem = file.stem

            # ファイル名中の数字を取得
            nums = re.findall(r"\d+", stem)

            if not nums:
                continue

            num = int(nums[-1])

            if num > max_num:
                max_num = num
        
        return max_num+1


        

    def make_ready_ui(self):
        self.ready_win = tk.Toplevel(self.root)
        self.ready_win.title("立ち上げ")
        w, h = 300, 150

        # 画面中央に配置
        screen_w = self.ready_win.winfo_screenwidth()
        screen_h = self.ready_win.winfo_screenheight()
        x = (screen_w - w) // 2
        y = (screen_h - h) // 2
        self.ready_win.geometry(f"{w}x{h}+{x}+{y}")


        # 中央配置用のフレーム
        frame = tk.Frame(self.ready_win)
        frame.pack(expand=True, fill="both")

        tk.Label(
            frame,
            text="検査準備中",
            font=("Arial", 20, "bold")
        ).pack(expand=True)

        self.ready_win.update_idletasks()   # いったん描画準備
        self.ready_win.grab_set()

    


    # PLC接続
    def connect_PLC(self):
        if self.loop_stop:
            return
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
            self.stop_loop()
            return
        
    # 検査準備確認
    def check_ready(self):
        if self.loop_stop:
            if hasattr(self, "ready_win") and self.ready_win.winfo_exists():
                self.ready_win.destroy()
                self.ready_win = None
            return
        
        try:
            if self.connect:
                w0 = self.plc.read_word(0)
                w0 = set_word_byte_bit(w0, 0, 0, 1) # PC準備完了合図
                w0 = set_word_byte_bit(w0, 0, 7, 0) # 検査終了合図リセット
                self.plc.write_word(0, w0)
                # print(f"connect_0 = {w0:016b}")
        except Exception as e:
            messagebox.showerror("エラー", "準備失敗（信号送受信エラー）")
            
            self.stop_loop()
            return
        
        ################################
        # フラグリセット
        ################################

        if self.save_image_mode:
            self.inspection_1_start_ok = True
            self.inspection_2_a_start_ok = True
            self.inspection_2_b_start_ok = True  
        else:
            self.inspection_1_start_ok = True
            self.inspection_2_a_start_ok = False
            self.inspection_2_b_start_ok = False

        self.inspection_1_done = False
        self.inspection_2_done = False
        self.inspection_all_done = False

        
        if hasattr(self, "ready_win") and self.ready_win.winfo_exists():
            self.ready_win.destroy()
            self.ready_win = None
        


    # PLCトリガー判断
    def read_PLC_trigger(self):
        try:
            if self.loop_stop:
                return

            while not self.loop_stop:

                # check_w0 = self.plc.read_word(0)
                # print(f"check_w0 = {check_w0:016b}")
                
                

                # 工程１トリガー
                if self.inspection_1_start_ok:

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
                    # print(f"w1={w1}, bit={pull_1_bit}, bin={w1:016b}")

                    if pull_1_bit == 1:
                        # print("引き込みます_1")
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
                                # print(f"w0:{w0:016b}")
                                self.plc.write_word(0, w0)
                                write_ok = True
                                break
                            except Exception as e:
                                print(f"PLC書込異常: {e}")
                                time.sleep(0.05)

                        if not write_ok:
                            continue
                        
                        self.root.after(0, lambda: self.result_label_inspection_1.configure(text="ー", fg_color="#EBEBEB", text_color="black"))
                        self.root.after(0, lambda: self.result_label_inspection_2.configure(text="ー", fg_color="#EBEBEB", text_color="black"))
                        self.root.after(0, lambda: self.result_label_inspection.configure(text="ー", fg_color="#EBEBEB", text_color="black"))
                        
                    
                        # 側面検査開始時キャンバスクリア
                        for canvas in self.canvases:
                            if not canvas in self.camera_canvases:
                                canvas.delete("all")
                                if hasattr(self, "result_ids"):
                                    self.result_ids.pop(canvas, None)
                                if hasattr(self, "result_image_refs"):
                                    self.result_image_refs.pop(canvas, None)

                        for i in range(6):
                            self.each_result_labels[i+1].config(text="",bg="black")
                            self.set_result_label(self.each_result_labels[i+1],False)

                        while not self.loop_stop:
                            # print("検査開始待ち_1")
                            try:
                                w1 = self.plc.read_word(1)
                            except Exception as e:
                                print(f"PLC読込異常: {e}")
                                time.sleep(0.05)
                                continue

                            inspection_1_bit = get_word_byte_bit(w1, 0, 2)
                                
                            if inspection_1_bit == 1:
                                self.inspection_diecast("linecamera")
                                break
                            time.sleep(0.05)
                        break
                        


                # 工程２_bトリガー
                if self.inspection_2_b_start_ok:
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

                    pull_2_bit = get_word_byte_bit(w1, 0, 3)
                    
                    # print(f"w1={w1}, bit={pull_2_bit}, bin={w1:016b}")

                    if pull_2_bit == 1:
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
                                self.plc.write_word(0, w0)
                                write_ok = True
                                break
                            except Exception as e:
                                print(f"PLC書込異常: {e}")
                                time.sleep(0.05)
                        if not write_ok:
                            continue

                        self.root.after(0, lambda: self.result_label_inspection_2.configure(text="ー", fg_color="#EBEBEB", text_color="black"))
                        self.root.after(0, lambda: self.result_label_inspection.configure(text="ー", fg_color="#EBEBEB", text_color="black"))
                    

                        for canvas in [self.canvas_5, self.canvas_6]:
                            if not canvas in self.camera_canvases:
                                canvas.delete("all")
                                if hasattr(self, "result_ids"):
                                    self.result_ids.pop(canvas, None)
                                if hasattr(self, "result_image_refs"):
                                    self.result_image_refs.pop(canvas, None)

                        self.set_result_label(self.each_result_labels[5],False)
                        self.set_result_label(self.each_result_labels[6],False)

                        


                        while not self.loop_stop:
                            
                            try:
                                w1 = self.plc.read_word(1)
                            except Exception as e:
                                print(f"PLC読込異常: {e}")
                                time.sleep(0.05)
                                continue
                            
                            inspection_2_b_bit = get_word_byte_bit(w1, 0, 5)
                                
                            if inspection_2_b_bit == 1:
                                self.inspection_diecast("areacamera_fit")
                                break
                            
                            time.sleep(0.1)
                        break


                # 工程２_aトリガー
                if self.inspection_2_a_start_ok:
                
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
                
                    inspection_2_b_bit = get_word_byte_bit(w1, 0, 4)
                        
                    if inspection_2_b_bit == 1:
                        self.inspection_diecast("areacamera_wire")
                        break
                    
                    time.sleep(0.05)

                time.sleep(0.1)


        except Exception as e:
            messagebox.showerror("トリガー待機エラー", f"{e}")
            self.stop_loop()
            return

    


    # PLC通信終了
    def close_PLC(self):
        
        if hasattr(self, 'plc') and self.connect:
            try:
                w0 = self.plc.read_word(0)
                w0 = set_word_byte_bit(w0, 0, 7, 1) # 終了合図

                w0 = set_word_byte_bit(w0, 0, 0, 0) # PC準備完了合図リセット
                w0 = set_word_byte_bit(w0, 0, 1, 0) # 工程１AI判定完了合図リセット
                w0 = set_word_byte_bit(w0, 0, 2, 0) # 工程１検査完了合図リセット
                w0 = set_word_byte_bit(w0, 0, 3, 0) # 工程１検査判定リセット
                w0 = set_word_byte_bit(w0, 1, 0, 0) # 反転合図リセット
                w0 = set_word_byte_bit(w0, 1, 1, 0) # 工程２AI判定完了合図リセット
                w0 = set_word_byte_bit(w0, 1, 2, 0) # 工程２検査完了合図リセット
                w0 = set_word_byte_bit(w0, 1, 3, 0) # 工程１検査判定リセット
                w0 = set_word_byte_bit(w0, 1, 4, 0) # 工程２再検査合図リセット
                self.plc.write_word(0, w0)
                
                print("PLC通信終了")
            except Exception as e:
                print(e)
            
        try:
            self.plc.stop()
        except:
            messagebox.showerror("エラー", "PLCの切断に失敗しました。")
        self.connect = False
            


    def do_nothing(self):
        if self.loop_stop:
            return
        time.sleep(0.1)
        

# =====================================================================================================================================================================================
# =====================================================================================================================================================================================

    def set_work(self):
        self.status_set_work = False
        while True:
            if  self.loop_stop:
                return
            
            if self.status_set_work:
                return
            time.sleep(0.1)
            
    def already_set_work(self):
        self.status_set_work = True


        

# =====================================================================================================================================================================================
# =====================================================================================================================================================================================

    
    # PLCエラー状態チェック用常時監視スレッド
    def check_PLC(self):
        while not self.loop_stop:
            w1 = self.plc.read_word(1)
            PLC_error = get_word_byte_bit(w1, 0, 7)
            if PLC_error == 1:
                self.stop_loop()
                return
            time.sleep(0.4)





# =====================================================================================================================================================================================
# =====================================================================================================================================================================================





# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # ダイカスト関係
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

    # ダイカスト検査画像保存フォルダ
    def make_folder_diecast(self):
        if self.loop_stop:
            return
        try:
            # CLC像保存フォルダ
            self.save_folder_CLC = self.result_data_save_path/"CLC"
            os.makedirs(self.save_folder_CLC, exist_ok=True)
            # MLC像保存フォルダ 
            self.save_folder_MLC = self.result_data_save_path/"MLC"
            os.makedirs(self.save_folder_MLC, exist_ok=True)


            # CLC全体画像保存フォルダ
            self.save_folder_CLC_origin = self.save_folder_CLC/"origin"
            os.makedirs(self.save_folder_CLC_origin, exist_ok=True)
            # 結果保存
            if not self.save_image_mode:
                self.save_folder_CLC_origin_result = self.save_folder_CLC/"result_original"
                os.makedirs(self.save_folder_CLC_origin_result, exist_ok=True)

            # CLCクロップ画像保存フォルダ
            self.save_folder_CLC_crop = self.save_folder_CLC/"cropped"
            os.makedirs(self.save_folder_CLC_crop, exist_ok=True)
            # 結果保存
            if not self.save_image_mode:
                self.save_folder_CLC_crop_result = self.save_folder_CLC/"result_cropped"
                os.makedirs(self.save_folder_CLC_crop_result, exist_ok=True)

            # MLC全体画像保存フォルダ
            self.save_folder_MLC_origin = self.save_folder_MLC/"origin"
            os.makedirs(self.save_folder_MLC_origin, exist_ok=True)
            # 結果保存
            if not self.save_image_mode:
                self.save_folder_MLC_origin_result = self.save_folder_MLC/"result_original"
                os.makedirs(self.save_folder_MLC_origin_result, exist_ok=True)

            # 内面像保存フォルダ
            self.save_folder_inside = self.result_data_save_path/"INSIDE"
            os.makedirs(self.save_folder_inside, exist_ok=True)

            # 結線側フォルダ
            self.save_folder_inside_wire = self.save_folder_inside/"wire"
            os.makedirs(self.save_folder_inside_wire, exist_ok=True)
            # 結果保存
            if not self.save_image_mode:
                self.save_folder_inside_wire_result = self.save_folder_inside/"result_wire"
                os.makedirs(self.save_folder_inside_wire_result, exist_ok=True)

            # 嵌合側フォルダ
            self.save_folder_inside_fit = self.save_folder_inside/"fit"
            os.makedirs(self.save_folder_inside_fit, exist_ok=True)
            # 結果保存
            if not self.save_image_mode:
                self.save_folder_inside_fit_result = self.save_folder_inside/"result_fit"
                os.makedirs(self.save_folder_inside_fit_result, exist_ok=True)
        
        
        except Exception as e:
            messagebox.showerror("エラー", "フォルダが作成できません")
            self.stop_loop()
    

    def check_AC(self):
        if self.loop_stop:
            return

    # モノクロラインカメラ開通
    def open_linecamera_mono(self):
        if self.loop_stop:
            return

        try:
            self.linecamera_mono = self.open_by_serial("25403939")
            self.linecamera_mono.GetNodeMap().GetNode("ExposureTimeAbs").SetValue(300.0) 
            self.linecamera_mono.GetNodeMap().GetNode("GainRaw").SetValue(256) 

            self.linecamera_mono.GetNodeMap().GetNode("AcquisitionLineRateAbs").SetValue(4000)

            self.linecamera_mono.StartGrabbing()

        except:
            messagebox.showerror("エラー", "モノクロのラインカメラが接続できません")
            self.stop_loop()
            return


    def close_linecamera_mono(self):
        try:
            if hasattr(self, "linecamera_mono") and self.linecamera_mono is not None:
                # 取得中なら停止
                if self.linecamera_mono.IsGrabbing():
                    self.linecamera_mono.StopGrabbing()

                # 開いていれば閉じる
                if self.linecamera_mono.IsOpen():
                    self.linecamera_mono.Close()

                self.linecamera_mono = None
                print("モノクロのラインカメラを切断成功")


        except Exception as e:
            messagebox.showerror("エラー", f"モノクロのラインカメラを切断できません\n{e}")
            


    # カラーラインカメラ開通
    def open_linecamera_color(self):
        if self.loop_stop:
            return
        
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
            messagebox.showerror("エラー", "カラーのラインカメラが接続できません")
            self.stop_loop()
            return



    def close_linecamera_color(self):
        try:
            if hasattr(self, "linecamera_color") and self.linecamera_color is not None:
                # 取得中なら停止
                if self.linecamera_color.IsGrabbing():
                    self.linecamera_color.StopGrabbing()

                # 開いていれば閉じる
                if self.linecamera_color.IsOpen():
                    self.linecamera_color.Close()

                self.linecamera_color = None

                print("カラーのラインカメラを切断成功")

            # converterも不要なら消しておく
            if hasattr(self, "conv"):
                self.conv = None

            

        except Exception as e:
            messagebox.showerror("エラー", f"カラーのラインカメラを切断できません\n{e}")
            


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



    def decide_filename(self):
        if self.loop_stop:
            return
        
        # 画像ファイルの番号決定
        CLC_existing_files = os.listdir(self.save_folder_CLC_origin)
        
        numbers = []

        for name in CLC_existing_files:
            match = re.fullmatch(r"(\d+)\.png", name)
            if match:
                numbers.append(int(match.group(1)))

        next_num = max(numbers) + 1 if numbers else 1
        



    def inspection_diecast(self,id):
        if id == "linecamera":
            if self.save_image_mode:
                self.root.after(0, lambda: self.result_label_inspection_1.configure(text=" 撮像中 ", fg_color="#EBEBEB", text_color="black"))
            else:
                self.root.after(0, lambda: self.result_label_inspection_1.configure(text=" 検査中 ", fg_color="#EBEBEB", text_color="black"))
            
            if not self.save_image_mode:
                self.inspection_1_start_ok = False
            self.inspection_1_done = False
            self.inspection_2_done = False
            self.inspection_all_done = False
            self.inspection_outside()
            if self.save_image_mode:
                return
            self.judge_LC_inspection() # 工程１＿判定

        elif id == "areacamera_fit":
            if self.save_image_mode:
                self.root.after(0, lambda: self.result_label_inspection_2.configure(text=" 撮像中 ", fg_color="#EBEBEB", text_color="black"))
            else:
                self.root.after(0, lambda: self.result_label_inspection_2.configure(text=" 検査中 ", fg_color="#EBEBEB", text_color="black"))
            if not self.save_image_mode:
                self.inspection_2_b_start_ok = False
            self.inspection_2_done = False
            self.inspection_all_done = False
            time.sleep(0.2)
            if self.save_image_mode:
                self.save_image_inside_fit()
            else:
                self.inspection_inside_fit()

        elif id == "areacamera_wire":
            if not self.save_image_mode:
                self.inspection_2_a_start_ok = False
            time.sleep(0.2)

            if self.save_image_mode:
                self.save_image_inside_wire()
                read_ok = False
                while True:
                    try:
                        w0 = self.plc.read_word(0)
                        read_ok = True
                        break
                    except Exception as e:
                            print(f"PLC読込異常: {e}")
                            time.sleep(0.05)
                    if not read_ok:
                        time.sleep(0.02)
                        continue

                w0 = set_word_byte_bit(w0, 1, 3, 1)
                w0 = set_word_byte_bit(w0, 1, 2, 1)
                self.plc.write_word(0, w0)
                self.root.after(0, lambda: self.result_label_inspection_2.configure(text=" saved ", fg_color="#EBEBEB", text_color="black"))
            else:
                self.inspection_inside_wire()

                self.judge_AC_inspection() # 工程２＿判定
                if self.save_image_mode:
                    return
                self.judge_diecast()



    def inspection_outside(self):
        if self.loop_stop:
            return
        
        
        # キャプチャ
        self.start_capture_linecamera()
        if self.save_image_mode:
            return
        # 解析
        self.inspection_CLC_all()
        self.inspection_CLC_cropped()
        self.inspection_MCL()
        



    # キャプチャスレッドの開始
    def start_capture_linecamera(self):
        if self.loop_stop:
            return
        
        try:
   
            self.capture_MLC_done = False
            self.capture_CLC_done = False

            if self.linecamera_color != None:
                self.thread_capture_CLC = threading.Thread(target=self.capture_CLC, daemon=True)
                self.thread_capture_CLC.start()
            if self.linecamera_mono != None:
                self.thread_capture_MLC = threading.Thread(target=self.capture_MLC, daemon=True)
                self.thread_capture_MLC.start()
        except Exception as e:
            print(f"キャプチャ開始ノードエラー：{e}")
            self.stop_loop()

    # 画像取得
    def capture_CLC(self):
        try:
            self.CLC_image = self.get_CLC_img()
        except Exception as e:
            print(f"MLCキャプチャ失敗：{e}")
            self.stop_loop()
            return

        #ラインカメラ画像のcrop前サイズは(2300,1800)        
        # self.CLC_image_croppped = self.CLC_image[750:1000, 0:self.CLC_max_lines]

        #ねじバリ部の切り出しに変更。上端で異常値が跳ね上がるので切り落とし
        self.CLC_image_croppped = self.CLC_image[50:550, 0:self.CLC_max_lines]
        # self.CLC_max_lines = 5000?
        self.capture_CLC_done = True

        roi_line = self.CLC_image_croppped.copy()

        # self.CLC_image_cropppedにコントラストをかける処理を追加
        # α・βによるコントラスト・明るさ補正
        # コントラスト係数 α
        # alpha = 1
        alpha = 1.5
        # alpha = 3.0

        # 明るさ補正値 β
        beta = 100
        # beta = 50
        # beta = 0
        # beta = -50
        # beta = -100

        # ねじHカット形状を白で塗りつぶし
        roi_line1 = cv2.line(roi_line, (0,0), (0,499), (255, 255, 255), thickness=400) #ネジ部分上書き
        roi_line2 = cv2.line(roi_line1, (1150,0), (1150,499), (255, 255, 255), thickness=350) #ネジ部分上書き
        roi_line3 = cv2.line(roi_line2, (2300,0), (2300,499), (255, 255, 255), thickness=400) #ネジ部分上書き

        self.CLC_image_croppped = cv2.convertScaleAbs(roi_line3, alpha=alpha, beta=beta)
        # self.CLC_image_croppped = cv2.convertScaleAbs(self.CLC_image_croppped, alpha=alpha, beta=beta)

        while not self.loop_stop:
            if self.capture_MLC_done and self.capture_CLC_done:
                read_ok = False
                while True:
                    try:
                        w0 = self.plc.read_word(0)
                        read_ok = True
                        break
                    except Exception as e:
                            print(f"PLC読込異常: {e}")
                            time.sleep(0.05)
                    if not read_ok:
                        time.sleep(0.02)
                        continue
            time.sleep(0.01)
            break

        w0 = set_word_byte_bit(w0, 0, 1, 1) # 1_取り出しOK合図
        self.plc.write_word(0, w0)

        if self.save_image_mode:
            path_clc_ori = self.save_folder_CLC_origin/self.next_filename
            cv2.imwrite(path_clc_ori,self.CLC_image)

            path_clc_crop = self.save_folder_CLC_crop/self.next_filename
            cv2.imwrite(path_clc_crop,self.CLC_image_croppped)

            self.sample_number += 1 

            read_ok = False
            while True:
                try:
                    w0 = self.plc.read_word(0)
                    read_ok = True
                    break
                except Exception as e:
                        print(f"PLC読込異常: {e}")
                        time.sleep(0.05)
                if not read_ok:
                    time.sleep(0.02)
                    continue

            w0 = set_word_byte_bit(w0, 0, 3, 1)
            w0 = set_word_byte_bit(w0, 0, 2, 1)
            self.plc.write_word(0, w0)
            
            self.root.after(0, lambda: self.result_label_inspection_1.configure(text=" saved ", fg_color="#EBEBEB", text_color="black"))
            print("ラインカメラ撮像完了")


     



    def capture_MLC(self):
        try:
            self.MLC_image = self.get_MLC_img()
        except Exception as e:
            print(f"MLCキャプチャ失敗：{e}")
            self.stop_loop()
            return
        
        self.capture_MLC_done = True

        if self.save_image_mode:
            self.next_filename = f"{self.sample_number}.png"

            path_mlc_ori = self.save_folder_MLC_origin/self.next_filename
            cv2.imwrite(path_mlc_ori,self.MLC_image)





    # カラーラインカメラ画像取得
    def get_CLC_img(self):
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

                    grab.Release()
 
                    break

            grab.Release()
        
        # 20260806_変更前の画像処理
        # try:
        #     # キー探索
        #     line_y = 875
        #     pt1 = (0,line_y)
        #     pt2 = (self.CLC_max_lines,line_y)
        #     kernel = np.ones((21,21), np.uint8)

        #     CLC_image_copy = CLC_image.copy()
        #     roi_line = cv2.line(CLC_image_copy, pt1, pt2, (0, 0, 0), thickness=40)
        #     img_gray = cv2.cvtColor(roi_line,cv2.COLOR_BGR2GRAY)
        #     erode = cv2.erode(img_gray,kernel,iterations = 1)
        #     _, binary = cv2.threshold(erode, 75, 255, cv2.THRESH_BINARY)


        try:
            # キー探索
            line_y = 875
            pt1 = (0,line_y)
            pt2 = (self.CLC_max_lines,line_y)
            # kernel = np.ones((21,21), np.uint8) # 縦の途切れ、横見切れあり(th_BIN時)
            # kernel = np.ones((55,11), np.uint8) #単純に長く伸ばして埋め（不適）
            kernel = np.ones((35,21), np.uint8) #Cannyにして余裕ができた

            CLC_image_copy = CLC_image.copy()
            # cv2.imwrite("/home/soyo/Pictures/20260820_debug/01_CLC_image.png", CLC_image_copy)
            
            roi_line = cv2.line(CLC_image_copy, pt1, pt2, (0, 0, 0), thickness=40)
            roi_line = cv2.line(roi_line, (0,250), (self.CLC_max_lines,250), (0, 0, 0), thickness=550) #ネジ部分上書き

            img_gray = cv2.cvtColor(roi_line,cv2.COLOR_BGR2GRAY)
            # erode = cv2.erode(img_gray,kernel,iterations = 1)
            # _, binary = cv2.threshold(erode, 75, 255, cv2.THRESH_BINARY)

            img_gray = cv2.GaussianBlur(img_gray, (15,15), 0)
            # cv2.imwrite("/home/soyo/Pictures/20260820_debug/02_gray_gauss.png", img_gray)

            # _, binary = cv2.threshold(img_gray, 80, 255, cv2.THRESH_BINARY)
            # cv2.imwrite("/home/soyo/Pictures/20260820_debug/03_thresh.png", binary)

            # Sobelでは太いラインが出ないのでCannyを試す
            # edges = cv2.Canny(img_gray, 50, 150)
            edges = cv2.Canny(img_gray, 45, 100)
            # cv2.imwrite("/home/soyo/Pictures/20260820_debug/03_Canny.png", edges)

            binary = cv2.bitwise_not(edges)
            # cv2.imwrite("/home/soyo/Pictures/20260820_debug/04_binary_"+ datetime.now().strftime("%Y%m%d_%H%M%S") +".png", binary)

            binary = cv2.erode(binary,kernel,iterations = 1)
            # cv2.imwrite("/home/soyo/Pictures/20260820_debug/04_binary_35−15_"+ datetime.now().strftime("%Y%m%d_%H%M%S") +".png", binary)
            h, w = CLC_image.shape[:2] 
            roi = binary[line_y:1700,:].copy()
            contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cx_key = []
            # roi_bgr = cv2.cvtColor(roi,cv2.COLOR_GRAY2BGR)
            for cnt in contours:
                area = cv2.contourArea(cnt)
            
                if 60000 < area < 105000 :
                    # print("area", area)
                    # cv2.drawContours(roi_bgr, [cnt], -1, (0,255,0), thickness=5)
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:   
                        cx = int(M["m10"] / M["m00"])  
                        cx_key.append(cx)

            cx_key.sort()
            print("cx_key", cx_key)

        except Exception as e:
                print(f"キー探索エラー：{e}")

        
        try:
            CLC_crop = CLC_image[0:h,cx_key[0]-35:cx_key[1]+35]
            final = cv2.resize(CLC_crop,(2300,1800))
        except Exception as e:
            print(e)
            final = cv2.resize(CLC_image,(2300,1800))

        
        return final



    # モノクロラインカメラ画像取得
    def get_MLC_img(self):
        line_buffer = []
        skip_count = 40
        frame_count = 0

        while self.linecamera_mono.IsGrabbing():

            grab = self.linecamera_mono.RetrieveResult(50, pylon.TimeoutHandling_ThrowException)

            if not grab.GrabSucceeded():
            # 失敗理由をログ
                try:
                    print("GrabFailed:", grab.GetErrorCode(), grab.GetErrorDescription())
                except Exception:
                    print("GrabFailed (no detail)")
                grab.Release()
                continue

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
                    final = np.hstack(line_buffer)
                    final = cv2.flip(final, 0)
                    grab.Release()
                    break

            grab.Release()

        return final


    def get_inspection_size(self,n=0):
        path = self.patchcore_detection.image_path_for_size[n]
        with Image.open(path) as img:
            w, h = img.size
        size = (w,h)
        return size



    def inspection_CLC_all(self):
        while True:
            if self.capture_MLC_done and self.capture_CLC_done:
                break
            time.sleep(0.01)
        self.inspection(self.CLC_image,0)

    def inspection_CLC_cropped(self):
        while True:
            if self.capture_MLC_done and self.capture_CLC_done:
                break
            time.sleep(0.01)
        self.inspection(self.CLC_image_croppped,1)

    def inspection_MCL(self):
        while True:
            if self.capture_MLC_done and self.capture_CLC_done:
                break
            time.sleep(0.01)
        self.inspection(self.MLC_image,2)

    # 検査
    def inspection(self,img,id):
        if self.loop_stop:
            return

        try:
            size = self.get_inspection_size(id)
            
            self.get_entry_score(self.setting.inspection_var[id][0],self.setting.inspection_var[id][1],self.setting.inspection_var[id][2],self.setting.inspection_var[id][3],self.setting.inspection_var[id][4] if len(self.setting.inspection_var[id]) > 4 else None)
            self.patchcore_detection.run_anomaly_detection_diecast(img,self.patchcore_detection.test_model_path[id],self.patchcore_detection.test_features_path[id],id,size,self.t_low)

            map = self.patchcore_detection.thresholded_map

            masked_map = self.patchcore_detection.anomaly_map_resized.copy()

            binmask = (map > 0).astype(np.uint8) 

            # if id == 0:
            #     exclusions = [
                # (0, 0, 1150, 100),
            #     (0,850, 1150, 900),
            #     (0, 0, 20, 900),
            #     (1130, 0, 1150, 900)
            #     ]
                

            # if id == 1:
            #     exclusions = [
            #     (0, 0, 20, 75),
            #     (1130, 0, 1150, 75)
            #     ]
                

            # if id == 2:
            #     exclusions = [
            #     (0, 0, 20, 100),
            #     (self.MLC_max_lines-20, 0, self.MLC_max_lines, 100)
            #     ]
            
            # for (x1, y1, x2, y2) in exclusions:
            #     binmask[y1:y2, x1:x2] = 0
            #     masked_map[y1:y2, x1:x2] = 0

            ########################################
            # 四隅無視
            ########################################
            h, w = binmask.shape[:2]

            # 端マスク割合は検査ごとに固定値（ここを直接書き換えて調整）
            if id == 0:      # 検査1 側面
                edge_ratio_x = 0.02
                edge_ratio_y = 0.07
            elif id == 1:    # 検査2 切り欠き
                edge_ratio_x = 0.02
                edge_ratio_y = 0.07
            else:            # 検査3 内面エッジ
                edge_ratio_x = 0.02
                edge_ratio_y = 0.07

            x_margin = int(w * edge_ratio_x)
            y_margin = int(h * edge_ratio_y)

            # 上
            binmask[:y_margin, :] = 0
            masked_map[:y_margin, :] = 0


            # 下
            binmask[h - y_margin:, :] = 0
            masked_map[h - y_margin:, :] = 0


            # 左
            binmask[:, :x_margin] = 0
            masked_map[:, :x_margin] = 0


            # 右
            binmask[:, w - x_margin:] = 0
            masked_map[:, w - x_margin:] = 0


            binmask_u8 = binmask * 255

            
            self.masked_map_max_score = masked_map.max()
            self.calc_prominence(masked_map)

            binmask_u8 = binmask * 255
            num, labels, stats, _ = cv2.connectedComponentsWithStats(binmask_u8, connectivity=8)

            kept_labels = []
            self.areas = []
            for i in range(1, num):  # 0は背景
                area = stats[i, cv2.CC_STAT_AREA]
                if area >= self.t_area:
                    self.areas.append(area)
                    kept_labels.append(i)

            keep_mask = np.isin(labels, kept_labels).astype(np.uint8) * 255
            self.anomaly_count = len(kept_labels)
            self.anomaly_max_area = max(self.areas) if self.areas else 0
            

            self.masked_map = map * (keep_mask > 0)
            if id == 0:
                print(f"側面スコア：{self.masked_map_max_score}、最大超過面積：{self.anomaly_max_area}、面積超過個数：{self.anomaly_count}")
            if id == 1:
                print(f"切り欠きスコア：{self.masked_map_max_score}、最大超過面積：{self.anomaly_max_area}、面積超過個数：{self.anomaly_count}")
            if id == 2:
                print(f"内面エッジスコア：{self.masked_map_max_score}、最大超過面積：{self.anomaly_max_area}、面積超過個数：{self.anomaly_count}")
            
    
            if self.t_high <= self.masked_map_max_score:
                self.result_inspection_1[id] = "NG"

            elif self.is_prominence_check() or (self.t_low <= self.masked_map_max_score < self.t_high and self.t_count < self.anomaly_count):
                self.result_inspection_1[id] = "CHECK"

            else:
                self.result_inspection_1[id] = "OK"

            # ========================================
            # 判定結果をCSVに保存
            # ========================================
            self.save_inspection_log(
                id=id,
                score=self.masked_map_max_score,
                max_area=self.anomaly_max_area,
                anomaly_count=self.anomaly_count,
                result=self.result_inspection_1[id])


            self.root.after(0, lambda :self.show_map_on_main(img,id,size))
        except Exception as e:
            print(f"工程１検査_解析エラー：{e}")
            self.stop_loop()
    
    def save_inspection_log(self, id, score, max_area, anomaly_count, result):
        log_dir = "/home/soyo/Documents/AIP/diecast_soyo/log"
        os.makedirs(log_dir, exist_ok=True)

        now = datetime.now()

        # 日付ごとにCSVを分ける
        log_path = os.path.join(
            log_dir,
            f"AI_inspection_log_{now.strftime('%Y%m%d')}.csv"
        )

        inspection_names = {
            0: "側面",
            1: "切り欠き",
            2: "内面エッジ",
            3: "結線側(ねじ側)内面検査",
            4: "嵌合側内面検査"
        }

        inspection_name = inspection_names.get(id, f"ID_{id}")

        # ファイルが新規作成か確認
        file_exists = os.path.exists(log_path)

        with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)

            # 新規ファイルの場合だけヘッダーを書く
            if not file_exists:
                writer.writerow([
                    "日時",
                    "ID",
                    "検査項目",
                    "スコア",
                    "最大超過面積",
                    "面積超過個数",
                    "判定"
                ])

            writer.writerow([
                now.strftime("%Y-%m-%d %H:%M:%S"),
                id,
                inspection_name,
                score,
                max_area,
                anomaly_count,
                result
            ])


    def show_map_on_main(self,img_base,id,size):
        try:
            if isinstance(img_base, Image.Image):
                base_rgb = np.array(img_base.convert("RGB"))       
            else:
                # img_base が cv2 由来 (BGR) の可能性が高い前提
                base_rgb = cv2.cvtColor(img_base, cv2.COLOR_BGR2RGB) 

            if self.result_inspection_1[id] == "NG":
                self.each_result_labels[id+1].config(text=self.result_inspection_1[id],bg="#E82A23",fg="white")
                self.set_result_label(self.each_result_labels[id+1],True)
            elif self.result_inspection_1[id] == "CHECK":
                self.each_result_labels[id+1].config(text=self.result_inspection_1[id],bg="orange",fg="white")
                self.set_result_label(self.each_result_labels[id+1],True)
            else:
                self.each_result_labels[id+1].config(text=self.result_inspection_1[id],bg="#499827",fg="white")
                self.set_result_label(self.each_result_labels[id+1],True)


            result_base_ready = np.array(base_rgb)
            result_base = cv2.resize(result_base_ready,size)
            if id != 2:
                result_base = cv2.flip(result_base, 1)

            test_base_map = cv2.cvtColor(result_base, cv2.COLOR_BGR2RGB)

            map_normalized = cv2.normalize(self.masked_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            thresholed_map_rgb = cv2.applyColorMap(map_normalized, cv2.COLORMAP_JET)
            thresholed_map_rgb = cv2.cvtColor(thresholed_map_rgb, cv2.COLOR_BGR2RGB)
            if id != 2:
                thresholed_map_rgb = cv2.flip(thresholed_map_rgb, 1)

            alpha = 0.5  # 背景の透明度
            beta = 0.8   # 異常マップの透明度
            result_map = cv2.addWeighted(test_base_map, alpha, thresholed_map_rgb, beta, 0)

            resized = self.resize_to_show(result_map)
            image_pil = Image.fromarray(result_map)
            image_pil_ori = Image.fromarray(result_base)
            image_pil_show = Image.fromarray(resized)
            result_map_tk_diecast = ImageTk.PhotoImage(image_pil_show)

            if not hasattr(self, 'result_image_refs'):
                self.result_image_refs = {}

            self.next_filename = f"{self.sample_number}.png"

            if id == 0:
                self.result_canvases.sort(
                    key=lambda c: self.all_canvases_order.index(c)
                )
                target_canvases = [self.result_canvases[0]]
                filename = self.save_folder_CLC_origin_result/self.next_filename
                filename_ori = self.save_folder_CLC_origin/self.next_filename

            if id == 1:
                target_canvases = self.result_canvases_2
                filename = self.save_folder_CLC_crop_result/self.next_filename
                filename_ori = self.save_folder_CLC_crop/self.next_filename

            if id == 2:
                target_canvases = self.result_canvases_3
                filename = self.save_folder_MLC_origin_result/self.next_filename
                filename_ori = self.save_folder_MLC_origin/self.next_filename

            image_pil.save(filename)
            image_pil_ori.save(filename_ori)

            for canvas in target_canvases:
                x = canvas.winfo_width() // 2
                y = canvas.winfo_height() // 2
                # print(x, y)

                self.result_image_refs[canvas] = result_map_tk_diecast

                if canvas not in self.result_ids:  # 初回描画
                    self.result_ids[canvas] = canvas.create_image(x, y, image=result_map_tk_diecast, anchor="center")
                    # print("1")
                else:  # 画像更新
                    canvas.itemconfig(self.result_ids[canvas], image=result_map_tk_diecast)

            if id == 2:
                self.inspection_1_done = True
        except Exception as e:
            print(f"工程１検査_描画エラー：{e}")
            self.stop_loop()


    def judge_LC_inspection(self):
        if self.loop_stop:
            return
        read_ok = False

        while not self.loop_stop:
            if self.inspection_1_done:
                try:
                    self.w0 = self.plc.read_word(0)
                    read_ok = True
                except Exception as e:
                        print(f"PLC読込異常: {e}")
                        time.sleep(0.05)

            if not read_ok:
                time.sleep(0.01)
                continue

            self.root.after(0,self.judge_LC_inspection_on_main)
            break

    def judge_LC_inspection_on_main(self):
        w0 = self.w0
        try:
            self.resolve_check_results(self.result_inspection_1,  "inspection_1")
            self.resolve_ng_results(self.result_inspection_1, "inspection_1")
        except Exception as e:
            print(f"仕分けエラー：{e}")

        
        s = set(filter(None, self.result_inspection_1))
        if "NG" in s:
            self.result_label_inspection_1.configure(text=" NG ", fg_color="#E82A23", text_color="white")
            # w0 = self.plc.read_word(0)
            w0 = set_word_byte_bit(w0, 0, 3, 0)
            w0 = set_word_byte_bit(w0, 0, 2, 1)
            print(f"w0:{w0:016b}")
            self.send_w0_async(w0)
            print("send_ng")
            self.sample_number += 1 # サンプル番号＋１
            self.inspection_1_start_ok = True
            
            self.i += 1
            self.ng_count_label.config(text=f"{self.i}")

        elif "再検査" in s:
            self.result_label_inspection_1.configure(text=" 再検査 ", fg_color="orange", text_color="white")
            # w0 = self.plc.read_word(0)
            w0 = set_word_byte_bit(w0, 0, 3, 0)
            w0 = set_word_byte_bit(w0, 0, 2, 1)
            print(f"w0:{w0:016b}")
            self.send_w0_async(w0)
            print("send_reinspection")
            self.inspection_1_start_ok = True
        else:
            self.result_label_inspection_1.configure(text=" OK ", fg_color="#499827", text_color="white")
            # w0 = self.plc.read_word(0)
            w0 = set_word_byte_bit(w0, 0, 3, 1)
            w0 = set_word_byte_bit(w0, 0, 2, 1)
            print(f"w0:{w0:016b}")
            self.send_w0_async(w0)
            print("send_ok")
            self.inspection_2_b_start_ok = True


    def send_w0_async(self, w0):
        def task():
            try:
                self.plc.write_word(0, w0)
            except Exception as e:
                print(f"PLC書込異常: {e}")

        threading.Thread(target=task, daemon=True).start()

            
    # CHECKの分類
    def resolve_check_results(self, result_list, result_type):

        # if any(value != "OK" for value in result_list):
        #     self.not_OK_sound()

        popup_positions = {
            "inspection_1": {
                0: (50, 600),
                1: (450, 600),
                2: (850, 600),
            },
            "inspection_2": {
                0: (450, 50),
                1: (850, 50),
            }
        }

        for i, value in enumerate(result_list):
            if value == "CHECK":

                result = tk.StringVar(value="")
                win = ctk.CTkToplevel(self.root)

                x, y = popup_positions[result_type].get(i, (300, 300))
                win.geometry(f"500x250+{x}+{y}")

                if result_list == self.result_inspection_1:  # 工程１の検査
                    text = f"判定画像{i + 1}はどちらですか"
                else:
                    text = f"判定画像{i + 5}はどちらですか"

                ctk.CTkLabel(
                    win,
                    text=text,
                    font=("Arial", 18)
                ).pack(pady=30)

                frame = ctk.CTkFrame(win, fg_color="transparent")
                frame.pack(pady=20)

                def select_ok():
                    result.set("OK")
                    win.destroy()

                def select_ng():
                    result.set("NG")
                    win.destroy()

                ctk.CTkButton(
                    frame,
                    text="OK",
                    width=120,
                    height=55,
                    font=("Arial", 20, "bold"),
                    fg_color="#6FBB4C",
                    hover_color="#499827",
                    text_color="white",
                    corner_radius=6,
                    command=select_ok
                ).pack(side="left", padx=20)

                ctk.CTkButton(
                    frame,
                    text="NG",
                    width=120,
                    height=55,
                    font=("Arial", 20, "bold"),
                    fg_color="#DB403B",
                    hover_color="#E82A23",
                    text_color="white",
                    corner_radius=6,
                    command=select_ng
                ).pack(side="left", padx=20)

                win.grab_set()
                win.wait_window()

                result_list[i] = result.get()

                if result_list == self.result_inspection_1: # 工程１の検査
                    if result_list[i] == "NG":
                        self.each_result_labels[i+1].config(text=result_list[i],bg="#E82A23",fg="white")
                        
                    else:
                        self.each_result_labels[i+1].config(text=result_list[i],bg="#499827",fg="white")

                
                else:   # 工程２の検査
                    if result_list[i] == "NG":
                        self.each_result_labels[i+5].config(text=result_list[i],bg="#E82A23",fg="white")
                        
                    else:
                        self.each_result_labels[i+5].config(text=result_list[i],bg="#499827",fg="white")


    # NGの分類
    def resolve_ng_results(self, result_list, result_type):
        popup_positions = {
            "inspection_1": {
                0: (50, 600),
                1: (450, 600),
                2: (850, 600),
            },
            "inspection_2": {
                0: (450, 50),
                1: (850, 50),
            }
        }

        for i, value in enumerate(result_list):
            if value == "NG":

                # result = tk.StringVar(value="")
                # win = ctk.CTkToplevel(self.root)

                # 以下、現在のポップアップ処理をそのまま記述


                result = tk.StringVar(value="")
                win = ctk.CTkToplevel(self.root)

                x, y = popup_positions[result_type].get(i, (300, 300))
                win.geometry(f"500x350+{x}+{y}")

                if result_list == self.result_inspection_1:  # 工程１の検査
                    text = f"判定画像{i + 1}はどうしますか"
                else:  # 工程２の検査
                    text = f"判定画像{i + 5}はどうしますか"

                ctk.CTkLabel(
                    win,
                    text=text,
                    font=("Arial", 18)
                ).pack(pady=30)

                frame = ctk.CTkFrame(win, fg_color="transparent")
                frame.pack(pady=20)

                def select_re_inspection():
                    result.set("再検査")
                    win.destroy()

                def select_ng():
                    result.set("NG")
                    win.destroy()

                def select_ok():
                    answer = messagebox.askyesno(
                        "確認",
                        "本当に良品でいいですか？",
                        parent=win
                    )

                    if answer:
                        result.set("OK")
                        win.destroy()

                ctk.CTkButton(
                    frame,
                    text="再検査",
                    width=120,
                    height=55,
                    font=("Arial", 20, "bold"),
                    fg_color="#D3D3D3",
                    hover_color="#A9A9A9",
                    border_color="#9C9C9C",
                    border_width=1,
                    text_color="black",
                    corner_radius=6,
                    command=select_re_inspection
                ).grid(row=0, column=0, padx=20, pady=10)

                ctk.CTkButton(
                    frame,
                    text="NG確定",
                    width=120,
                    height=55,
                    font=("Arial", 20, "bold"),
                    fg_color="#DB403B",
                    hover_color="#E82A23",
                    text_color="white",
                    corner_radius=6,
                    command=select_ng
                ).grid(row=0, column=1, padx=20, pady=10)

                ctk.CTkButton(
                    frame,
                    text="良品認定",
                    width=120,
                    height=55,
                    font=("Arial", 20, "bold"),
                    fg_color="#6FBB4C",
                    hover_color="#499827",
                    text_color="white",
                    corner_radius=6,
                    command=select_ok
                ).grid(row=1, column=0, columnspan=2, pady=10)

                win.grab_set()
                win.wait_window()

                result_list[i] = result.get()

                if result_list == self.result_inspection_1: # 工程１の検査
                # if result_type == "inspection_1":
                    if result_list[i] == "NG":
                        self.each_result_labels[i+1].config(text=result_list[i],bg="#E82A23",fg="white")
                    elif result_list[i] == "再検査":   # 再検査の場合
                        self.each_result_labels[i+1].config(text=result_list[i],bg="orange",fg="white")
                    else:
                        self.each_result_labels[i+1].config(text=result_list[i],bg="#499827",fg="white")


                else:  # 工程２の検査
                    if result_list[i] == "NG":
                        self.each_result_labels[i+5].config(text=result_list[i],bg="#E82A23",fg="white")
                    elif result_list[i] == "再検査":   # 再検査の場合
                        self.each_result_labels[i+5].config(text=result_list[i],bg="orange",fg="white")
                    else:
                        # self.each_result_labels[i+5].config(text=result_list[i],bg="gre#499827en",fg="white")
                        self.each_result_labels[i+5].config(text=result_list[i],bg="#499827",fg="white")


    def judge_diecast(self):
        
        if self.loop_stop:
            return

        while not self.loop_stop:
            if self.inspection_all_done:
                self.root.after(0,self.judge_diecast_on_main)
                break
            time.sleep(0.1)
        

    def judge_diecast_on_main(self):
        # print("最終ジャッジ")

        s = set(filter(None, self.result_inspection_1+self.result_inspection_2))
        if "NG" in s:
            self.result_label_inspection.configure(text=" NG ", fg_color="#E82A23", text_color="white")
            self.i += 1
            self.ng_count_label.config(text=f"{self.i}")
        elif "再検査" in s:
            self.result_label_inspection.configure(text="再検査", fg_color="orange", text_color="white")
        else:
            self.result_label_inspection.configure(text=" OK ", fg_color="#499827", text_color="white")
            self.j += 1
            self.ok_count_label.config(text=f"{self.j}")


    def ready_for_diecast_inside(self):
        if self.loop_stop:
            return


    #################################################
    # 内面画像保存
    #################################################
    def save_image_inside_wire(self):
        if  self.loop_stop:
                return
        img = self.processed_img_format_ready.copy()

        # 工程２AI判定終了フラグ（取り出しok)、
        read_ok = False
        while True:
            try:
                w0 = self.plc.read_word(0)
                read_ok = True
                break
            except Exception as e:
                    print(f"PLC読込異常: {e}")
                    time.sleep(0.05)
            if not read_ok:
                time.sleep(0.01)
                continue

        w0 = set_word_byte_bit(w0, 1, 1, 1) # 取り出しOK
        w0 = set_word_byte_bit(w0, 1, 0, 0) # 回転要求リセット
        self.plc.write_word(0, w0)

        if img.ndim == 3 and img.shape[2] == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            img_bgr = img
        
        img_med = cv2.medianBlur(img_bgr, 11)

        size = img.shape[:2]

        try:
            img_gray = cv2.cvtColor(img_med,cv2.COLOR_BGR2GRAY)
        
            _, binary = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)

            contours,_ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            # 半径つきでリスト化
            contour_infos = []

            for cnt in contours:
                (x, y), r = cv2.minEnclosingCircle(cnt)
                contour_infos.append((cnt, x, y, r))

            # 半径が大きい順に並べる
            contour_infos.sort(key=lambda v: v[3], reverse=True)

            cnt1, x1, y1, r1 = contour_infos[1]

            cx_wire, cy_wire = int(x1), int(y1)


            mask_outline = np.zeros(size, dtype=np.uint8) 

            # 一番大きい輪郭の中を白で塗る
            cv2.drawContours(mask_outline, [cnt1], -1, 255, thickness=-1)

            # 元画像にマスク適用：輪郭の外は黒
            masked_img_wire = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_outline)
            

            rotation_needed = self.angle_deg - 90
            rotation_matrix = cv2.getRotationMatrix2D((cx_wire, cy_wire), rotation_needed, 1.0)
            rotated_img = cv2.warpAffine(masked_img_wire, rotation_matrix, (binary.shape[1], binary.shape[0]),  
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0))

            img_re = rotated_img
        except Exception as e:
            print(f"工程２_撮像エラー：{e}")
            img_re = img_bgr
        
        img_save = cv2.cvtColor(img_re,cv2.COLOR_RGB2BGR)

        i = 0
        while True:
            
            filepath = os.path.join(self.save_folder_inside_wire, self.filename_inside_folder)
            if not os.path.exists(filepath):
                break
            i += 1

        while True:
            try:
                cv2.imwrite(filepath, img_save)
                break
            except:
                time.sleep(0.01)


    # 勘合側
    def save_image_inside_fit(self): 
        if  self.loop_stop:
                return
        img = self.processed_img_format_ready.copy()

        # 回転（戻し）要求
        read_ok = False
        while True:
            try:
                w0 = self.plc.read_word(0)
                read_ok = True
                break
            except Exception as e:
                    print(f"PLC読込異常: {e}")
                    time.sleep(0.05)
            if not read_ok:
                time.sleep(0.01)
                continue

        w0 = set_word_byte_bit(w0, 1, 0, 1)  # 回転して
        self.plc.write_word(0, w0)

        if img.ndim == 3 and img.shape[2] == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            img_bgr = img

        size = img.shape[:2]

        try:
            img_med = cv2.medianBlur(img_bgr, 7)

            img_gray = cv2.cvtColor(img_med,cv2.COLOR_BGR2GRAY)
        
            _, binary = cv2.threshold(img_gray, 80, 255, cv2.THRESH_BINARY)

            contours,_ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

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
            h, w = img.shape[:2]
            mask_2 = np.zeros((w,h), dtype=np.uint8)

            # 一番大きい輪郭の中を白で塗る
            cv2.drawContours(mask_2, [cnt1], -1, 255, thickness=-1)

            # 元画像にマスク適用：輪郭の外は黒
            masked_img = cv2.bitwise_and(img, img, mask=mask_2)

            contour_infos_2 = []

            _, binary_2 = cv2.threshold(img_gray, 250, 255, cv2.THRESH_BINARY)
            contours,_ = cv2.findContours(binary_2, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                (x, y), r = cv2.minEnclosingCircle(cnt)
                area = cv2.contourArea(cnt)
                if 220000< area < 250000: 
                    contour_infos_2.append((cnt, x, y, r, area))

            # contour_infos_2.sort(key=lambda v: v[4], reverse=True)

            cnt1, x_c, y_c, r_c, _ = contour_infos_2[0]

            cx,cy =int(x_c),int(y_c)
            
            min_dist = float("inf")
            inner_point = None

            for point in cnt1:
                px, py = point[0]
                dist = np.hypot(px - cx, py - cy)
                if dist < min_dist:
                    min_dist = dist
                    inner_point = (px, py)

            angle_rad = np.arctan2(cy - inner_point[1], inner_point[0] - cx)
            self.angle_deg = np.degrees(angle_rad)

            rotation_needed = 90 - self.angle_deg
            rotation_matrix = cv2.getRotationMatrix2D((cx, cy), rotation_needed, 1.0)
            rotated_img = cv2.warpAffine(masked_img, rotation_matrix, (binary_2.shape[1], binary_2.shape[0]),  
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0))

            img_re = rotated_img

        except Exception as e:
            print(f"工程２_撮像エラー(fit)：{e}")
            self.stop_loop()
            img_re = img_bgr

        img_save = cv2.cvtColor(img_re,cv2.COLOR_RGB2BGR)

        i = 0
        while True:
            filename = f"img_{i:04}.png"
            filepath = os.path.join(self.save_folder_inside_fit, filename)
            if not os.path.exists(filepath):
                self.filename_inside_folder = filename
                break
            i += 1

        while True:
            try:
                cv2.imwrite(filepath, img_save)
                break
            except:
                time.sleep(0.01)


            
        


    

    ##################################
    # 内面検査
    ##################################
    # 結線側
    def inspection_inside_wire(self):
        if  self.loop_stop:
                return
        time.sleep(0.1)
        # time.sleep(10)
        img = self.processed_img_format_original.copy()
        cv2.imwrite("/home/soyo/Pictures/20261104_debug/04_wire_inspection_img.png", img)


        # 工程２AI判定終了フラグ（取り出しok)、
        read_ok = False
        while True:
            try:
                w0 = self.plc.read_word(0)
                read_ok = True
                break
            except Exception as e:
                    print(f"PLC読込異常: {e}")
                    time.sleep(0.05)
            if not read_ok:
                time.sleep(0.01)
                continue

        w0 = set_word_byte_bit(w0, 1, 1, 1) # 取り出しOK
        w0 = set_word_byte_bit(w0, 1, 0, 0) # 回転要求リセット
        self.plc.write_word(0, w0)
        
        if img.ndim == 3 and img.shape[2] == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            img_bgr = img
        
        img_med = cv2.medianBlur(img_bgr, 11)
        size = self.get_inspection_size(3)

        try:
            # shell_mask.pyを導入
            # シェル部分だけの円形マスク（shell_mask.py）
            # debug_prefix を付けると確認用画像を書き出す。不要になったら外す
            mask_outline, cx_wire, cy_wire, _r_wire = make_shell_circle_mask(
                img_bgr,
                debug_prefix="/home/soyo/Pictures/20261104_debug/04_wire",
            )

            # img_gray = cv2.cvtColor(img_med,cv2.COLOR_BGR2GRAY)
        
            # _, binary = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)

            # # # マスク用処理で途切れるので膨張を追加
            # # kernel = np.ones((5,5), np.uint8)
            # # dia = cv2.dilate(binary, kernel, literations=1)
            # # cv2.imwrite("/home/soyo/Pictures/20261104_debug/04_wire_dialate.png", dia)

            # # contours,_ = cv2.findContours(dia, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            # contours,_ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            # # 半径つきでリスト化
            # contour_infos = []

            # for cnt in contours:
            #     (x, y), r = cv2.minEnclosingCircle(cnt)
            #     contour_infos.append((cnt, x, y, r))

            # # 半径が大きい順に並べる
            # contour_infos.sort(key=lambda v: v[3], reverse=True)

            # cnt1, x1, y1, r1 = contour_infos[1]

            # cx_wire, cy_wire = int(x1), int(y1)

            # mask_size = img.shape[:2]

            # mask_outline = np.zeros(mask_size, dtype=np.uint8) 

            # # 一番大きい輪郭の中を白で塗る
            # cv2.drawContours(mask_outline, [cnt1], -1, 255, thickness=-1)
            # # cv2.imwrite("/home/soyo/Pictures/20261104_debug/04_wire_mask.png", mask_outline)


            # 元画像にandマスク適用：輪郭の外は黒になる
            masked_img_wire = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_outline)
            
            print("w")

            rotation_needed = self.angle_deg - 90
            rotation_matrix = cv2.getRotationMatrix2D((cx_wire, cy_wire), rotation_needed, 1.0)
            rotated_img = cv2.warpAffine(masked_img_wire, rotation_matrix, (masked_img_wire.shape[1], masked_img_wire.shape[0]),  
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0))

            img_re = cv2.resize(rotated_img,size)

        except Exception as e:
            print(f"工程２_結線側_撮像エラー：{e}")
            img_re = cv2.resize(img_bgr,size)
            

        self.get_entry_score(self.setting.inspection_var[3][0],self.setting.inspection_var[3][1],self.setting.inspection_var[3][2],self.setting.inspection_var[3][3],self.setting.inspection_var[3][4] if len(self.setting.inspection_var[3]) > 4 else None)

        # cv2.imwrite("/home/soyo/Pictures/20261104_debug/04_wire_inspection_img_processed.png", img_re)
    
        if  not self.loop_stop:
            self.patchcore_detection.run_anomaly_detection_diecast(img_re,self.patchcore_detection.test_model_path[3],self.patchcore_detection.test_features_path[3],3,size,self.t_low)
            map = self.patchcore_detection.thresholded_map
            masked_map = self.patchcore_detection.anomaly_map_resized.copy()
            try:
                binmask = (map > 0).astype(np.uint8)

                ########################################
                # 四隅無視（検査1〜3と同様の端マスク）
                # 端は黒背景と金属の境界で異常値が跳ねやすいため評価から外す
                # 比率は検査4 結線側の固定値（ここを直接書き換えて調整）
                ########################################
                h, w = binmask.shape[:2]
                edge_ratio_x = 0.03
                edge_ratio_y = 0.03
                x_margin = int(w * edge_ratio_x)
                y_margin = int(h * edge_ratio_y)
                # 上
                binmask[:y_margin, :] = 0
                masked_map[:y_margin, :] = 0
                # 下
                binmask[h - y_margin:, :] = 0
                masked_map[h - y_margin:, :] = 0
                # 左
                binmask[:, :x_margin] = 0
                masked_map[:, :x_margin] = 0
                # 右
                binmask[:, w - x_margin:] = 0
                masked_map[:, w - x_margin:] = 0

                self.masked_map_max_score = masked_map.max()
                self.calc_prominence(masked_map)

                binmask_u8 = binmask * 255
                num, labels, stats, _ = cv2.connectedComponentsWithStats(binmask_u8, connectivity=8)

                kept_labels = []
                self.areas = []
                for i in range(1, num):  # 0は背景
                    area = stats[i, cv2.CC_STAT_AREA]
                    if area >= self.t_area:
                        self.areas.append(area)
                        kept_labels.append(i)

                keep_mask = np.isin(labels, kept_labels).astype(np.uint8) * 255
                self.anomaly_count = len(kept_labels)
                self.anomaly_max_area = max(self.areas) if self.areas else 0
                
                self.masked_map = map * (keep_mask > 0)
                print(f"結線側スコア：{self.masked_map_max_score}、最大超過面積：{self.anomaly_max_area}、面積超過個数：{self.anomaly_count}")
            except Exception as e:
                print("結線側解析失敗")
                self.stop_loop()


            try:
                if self.t_high <= self.masked_map_max_score:
                    self.result_inspection_2[0] = "NG"

                elif self.is_prominence_check() or (self.t_low <= self.masked_map_max_score < self.t_high and self.t_count < self.anomaly_count):
                    self.result_inspection_2[0] = "CHECK"
                    
                else:
                    self.result_inspection_2[0] = "OK"

                # ========================================
                # 判定結果をCSVに保存
                # ========================================
                self.save_inspection_log(
                    id=3,
                    score=self.masked_map_max_score,
                    max_area=self.anomaly_max_area,
                    anomaly_count=self.anomaly_count,
                    result=self.result_inspection_2[0])

            except:
                print("結線側ジャッジ失敗")
                self.result_inspection_2[0] = "NG"
            
            
            self.root.after(0, lambda :self.show_result_inspection_main_diecast_inside(img_re,size,0))
        
        else:
            pass



    # 嵌合側
    def inspection_inside_fit(self):
        if  self.loop_stop:
                return
        time.sleep(0.1)
        # time.sleep(10)
        img = self.processed_img_format_original.copy()
        # cv2.imwrite("/home/soyo/Pictures/20261104_debug/05_fit_inspection_img.png", img)

        # 回転（戻し）要求
        read_ok = False
        while True:
            try:
                w0 = self.plc.read_word(0)
                read_ok = True
                break
            except Exception as e:
                    print(f"PLC読込異常: {e}")
                    time.sleep(0.05)
            if not read_ok:
                time.sleep(0.01)
                continue

        w0 = set_word_byte_bit(w0, 1, 0, 1)  # 回転して
        self.plc.write_word(0, w0)



        if img.ndim == 3 and img.shape[2] == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            img_bgr = img

        size = self.get_inspection_size(4)

        try:
            img_med = cv2.medianBlur(img_bgr, 7)

            img_gray = cv2.cvtColor(img_med,cv2.COLOR_BGR2GRAY)
        
            _, binary = cv2.threshold(img_gray, 80, 255, cv2.THRESH_BINARY)

            contours,_ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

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
            h, w = img.shape[:2]
            mask_2 = np.zeros((w,h), dtype=np.uint8)

            # 一番大きい輪郭の中を白で塗る
            cv2.drawContours(mask_2, [cnt1], -1, 255, thickness=-1)
            # cv2.imwrite("/home/soyo/Pictures/20261104_debug/05_fit_mask2.png", mask_2)


            # 元画像にマスク適用：輪郭の外は黒
            masked_img_fit = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_2)

            contour_infos_2 = []

            _, binary = cv2.threshold(img_gray, 250, 255, cv2.THRESH_BINARY)
            contours,_ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                (x, y), r = cv2.minEnclosingCircle(cnt)
                area = cv2.contourArea(cnt)
                if 220000< area < 250000: 
                    contour_infos_2.append((cnt, x, y, r, area))
                    print("嵌合側向き確認エリア", area)


            contour_infos_2.sort(key=lambda v: v[4], reverse=True)

            cnt1, x_c, y_c, r_c, _ = contour_infos_2[0]

            cx,cy =int(x_c),int(y_c)

            min_dist = float("inf")
            inner_point = None

            for point in cnt1:
                px, py = point[0]
                dist = np.hypot(px - cx, py - cy)
                if dist < min_dist:
                    min_dist = dist
                    inner_point = (px, py)

            angle_rad = np.arctan2(cy - inner_point[1], inner_point[0] - cx)
            self.angle_deg = np.degrees(angle_rad)

            rotation_needed = 90 - self.angle_deg
            rotation_matrix = cv2.getRotationMatrix2D((cx, cy), rotation_needed, 1.0)
            rotated_img = cv2.warpAffine(masked_img_fit, rotation_matrix, (binary.shape[1], binary.shape[0]),  
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0))

            img_re = cv2.resize(rotated_img,size)

        except Exception as e:
            print(f"工程２_嵌合側_撮像エラー{e}")
            img_re = cv2.resize(img_bgr,size)
            


        self.get_entry_score(self.setting.inspection_var[4][0],self.setting.inspection_var[4][1],self.setting.inspection_var[4][2],self.setting.inspection_var[4][3],self.setting.inspection_var[4][4] if len(self.setting.inspection_var[4]) > 4 else None)
        
        
        if  not self.loop_stop:
            try:
                self.patchcore_detection.run_anomaly_detection_diecast(img_re,self.patchcore_detection.test_model_path[4],self.patchcore_detection.test_features_path[4],4,size,self.t_low)
            
                map = self.patchcore_detection.thresholded_map
                masked_map = self.patchcore_detection.anomaly_map_resized.copy()
                binmask = (map > 0).astype(np.uint8)

                ########################################
                # 四隅無視（検査1〜3と同様の端マスク）
                # 端は黒背景と金属の境界で異常値が跳ねやすいため評価から外す
                # 比率は検査5 嵌合側の固定値（ここを直接書き換えて調整）
                ########################################
                h, w = binmask.shape[:2]
                edge_ratio_x = 0.03
                edge_ratio_y = 0.03
                x_margin = int(w * edge_ratio_x)
                y_margin = int(h * edge_ratio_y)
                # 上
                binmask[:y_margin, :] = 0
                masked_map[:y_margin, :] = 0
                # 下
                binmask[h - y_margin:, :] = 0
                masked_map[h - y_margin:, :] = 0
                # 左
                binmask[:, :x_margin] = 0
                masked_map[:, :x_margin] = 0
                # 右
                binmask[:, w - x_margin:] = 0
                masked_map[:, w - x_margin:] = 0

                self.masked_map_max_score = masked_map.max()
                self.calc_prominence(masked_map)

                binmask_u8 = binmask * 255
                num, labels, stats, _ = cv2.connectedComponentsWithStats(binmask_u8, connectivity=8)

                kept_labels = []
                self.areas = []
                for i in range(1, num):  # 0は背景
                    area = stats[i, cv2.CC_STAT_AREA]
                    if area >= self.t_area:
                        self.areas.append(area)
                        kept_labels.append(i)

                keep_mask = np.isin(labels, kept_labels).astype(np.uint8) * 255
                self.anomaly_count = len(kept_labels)
                self.anomaly_max_area = max(self.areas) if self.areas else 0
                
            
                self.masked_map = map * (keep_mask > 0)
                print(f"嵌合側スコア：{self.masked_map_max_score}、最大超過面積：{self.anomaly_max_area}、面積超過個数：{self.anomaly_count}")
            
            except Exception as e:
                print("嵌合側解析失敗")
                self.stop_loop()


            try:
                if self.t_high <= self.masked_map_max_score:
                    self.result_inspection_2[1] = "NG"

                elif self.is_prominence_check() or (self.t_low <= self.masked_map_max_score < self.t_high and self.t_count < self.anomaly_count):
                    self.result_inspection_2[1] = "CHECK"
                    
                else:
                    self.result_inspection_2[1] = "OK"

                # ========================================
                # 判定結果をCSVに保存
                # ========================================
                self.save_inspection_log(
                    id=4,
                    score=self.masked_map_max_score,
                    max_area=self.anomaly_max_area,
                    anomaly_count=self.anomaly_count,
                    result=self.result_inspection_2[1])

            except:
                print("嵌合側ジャッジ失敗")
                self.result_inspection_2[1] = "NG"

            


            self.root.after(0, lambda :self.show_result_inspection_main_diecast_inside(img_re,size,1))
     
            self.inspection_2_a_start_ok = True
        else:
            pass


    def judge_AC_inspection(self):
        if self.loop_stop:
            return

        read_ok = False

        while not self.loop_stop:
            if self.inspection_2_done:
                try:
                    self.w0 = self.plc.read_word(0)
                    read_ok = True
                except Exception as e:
                        print(f"PLC読込異常: {e}")
                        time.sleep(0.05)

            if not read_ok:
                time.sleep(0.05)
                continue

            self.root.after(0,self.judge_AC_inspection_on_main)
            break
    

    def judge_AC_inspection_on_main(self):
        w0 = self.w0
        try:
            self.resolve_check_results(self.result_inspection_2, "inspection_2")
            self.resolve_ng_results(self.result_inspection_2, "inspection_2")
        except Exception as e:
            print(e)

        
        s = set(filter(None, self.result_inspection_2))
        if "NG" in s:
            self.result_label_inspection_2.configure(text=" NG ", fg_color="#E82A23", text_color="white")
            # w0 = self.plc.read_word(0)
            w0 = set_word_byte_bit(w0, 1, 3, 0)
            w0 = set_word_byte_bit(w0, 1, 2, 1)
            print(f"w0:{w0:016b}")
            self.send_w0_async(w0)
            print("send_ng")
            self.sample_number += 1 # サンプル番号＋１
            self.inspection_1_start_ok = True
            
        elif "再検査" in s:
            self.result_label_inspection_2.configure(text=" 再検査 ", fg_color="orange", text_color="white")
            # w0 = self.plc.read_word(0)
            w0 = set_word_byte_bit(w0, 1, 3, 0)
            w0 = set_word_byte_bit(w0, 1, 4, 1)
            w0 = set_word_byte_bit(w0, 1, 2, 1)
            print(f"w0:{w0:016b}")
            self.send_w0_async(w0)
            print("send_reinspection")
            self.inspection_2_b_start_ok = True

        else:
            self.result_label_inspection_2.configure(text=" OK ", fg_color="#499827", text_color="white")
            # w0 = self.plc.read_word(0)
            w0 = set_word_byte_bit(w0, 1, 3, 1)
            w0 = set_word_byte_bit(w0, 1, 2, 1)
            print(f"w0:{w0:016b}")
            self.send_w0_async(w0)
            print("send_ok")
            self.sample_number += 1 # サンプル番号＋１
            self.inspection_1_start_ok = True

        self.inspection_all_done = True

        
            

    # 結果表示
    def show_result_inspection_main_diecast_inside(self,img,size,id):

        self.result_base_ready = np.array(img)
        self.result_base = cv2.resize(self.result_base_ready,size)
        self.test_base_map = cv2.cvtColor(self.result_base, cv2.COLOR_BGR2RGB)

        map_normalized = cv2.normalize(self.masked_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        self.thresholed_map_rgb = cv2.applyColorMap(map_normalized, cv2.COLORMAP_JET)
        self.thresholed_map_rgb = cv2.cvtColor(self.thresholed_map_rgb, cv2.COLOR_BGR2RGB)

        alpha = 0.5  # 背景の透明度
        beta = 0.8   # 異常マップの透明度
        self.result_map = cv2.addWeighted(self.test_base_map, alpha, self.thresholed_map_rgb, beta, 0)
        self.resized = self.resize_to_show(self.result_map)
        self.image_pil = Image.fromarray(self.result_map)
        self.image_pil_original = Image.fromarray(self.result_base)
        self.image_pil_show = Image.fromarray(self.resized)
        self.result_map_tk = ImageTk.PhotoImage(self.image_pil_show)

        if not hasattr(self, 'result_image_refs'):
            self.result_image_refs = {}

        if id == 0:
            target_canvases = self.result_canvases_5
            filename = self.save_folder_inside_wire_result/self.next_filename
            filename_ori = self.save_folder_inside_wire/self.next_filename

        if id == 1:
            target_canvases = self.result_canvases_6
            filename = self.save_folder_inside_fit_result/self.next_filename
            filename_ori = self.save_folder_inside_fit/self.next_filename

        self.image_pil.save(filename)
        self.image_pil_original.save(filename_ori)


        for canvas in target_canvases:
            x = canvas.winfo_width() // 2
            y = canvas.winfo_height() // 2
            # print(x, y)

            self.result_image_refs[canvas] = self.result_map_tk

            if canvas not in self.result_ids:  # 初回描画
                self.result_ids[canvas] = canvas.create_image(x, y, image=self.result_map_tk, anchor="center")
            else:  # 画像更新
                canvas.itemconfig(self.result_ids[canvas], image=self.result_map_tk)

        if self.result_inspection_2[id] == "NG":
            self.each_result_labels[id+5].config(text=self.result_inspection_2[id],bg="#E82A23",fg="white")
            self.set_result_label(self.each_result_labels[id+5],True)
        elif self.result_inspection_2[id] == "CHECK":
            self.each_result_labels[id+5].config(text=self.result_inspection_2[id],bg="orange",fg="white")
            self.set_result_label(self.each_result_labels[id+5],True)
        else:
            self.each_result_labels[id+5].config(text=self.result_inspection_2[id],bg="#499827",fg="white")
            self.set_result_label(self.each_result_labels[id+5],True)

        if id == 0:
            print("2_done")
            self.inspection_2_done = True



    def count_and_save_main(self):
        if self.result_inspection == "ok":
            self.j += 1
            self.ok_count_label.config(text=f"{self.j}")

        else: 
            self.i += 1
            self.ng_count_label.config(text=f"{self.i}")


    def not_OK_sound(self):
        threading.Thread(
            target=self.go_sound,
            
            daemon=True
        ).start()

    def go_sound(self):
        
        if self.loop_stop:
            return
        fs = 44100

        stream = sd.OutputStream(
            samplerate=fs,
            channels=1,
            dtype="float32"
        )

        def prime_stream(seconds=0.08):

            silence = np.zeros((int(fs * seconds), 1), dtype=np.float32)
            stream.write(silence)
            sd.sleep(int(seconds * 1000))

        

        def beep(freq=300, duration=0.15, vol=0.4, fade=0.03):

            n = int(fs * duration)
            t = np.arange(n) / fs

            # 基音 + 少しズレた倍音（電子音感を弱める）
            wave = (
                1.0 * np.sin(2 * np.pi * freq * t) +
                0.18 * np.sin(2 * np.pi * (1.9 * freq) * t)
            )

            m = max(1, int(fs * fade))
            env = np.ones(n)

            # フェードを少し丸く（sqrt）
            env[:m] = np.sqrt(np.linspace(0, 1, m, endpoint=False))
            env[-m:] = np.sqrt(np.linspace(1, 0, m, endpoint=False))

            y = (vol * env * wave).astype(np.float32)
            stream.write(y.reshape(-1, 1))

        def tone(freq, duration, vol=0.22, decay=0.09, vibrato_rate=7, vibrato_depth=0.004):
            n = int(fs * duration)
            t = np.arange(n) / fs

            inst_freq = freq * (1 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t))
            phase = 2 * np.pi * np.cumsum(inst_freq) / fs

            wave = np.sin(phase) + 0.18 * np.sin(2 * phase)

            env = np.exp(-t / decay)

            y = (vol * env * wave).astype(np.float32)
            stream.write(y.reshape(-1, 1))

        def write_silence(seconds):
            silence = np.zeros((int(fs * seconds), 1), dtype=np.float32)
            stream.write(silence)

        try:
            stream.start()
            prime_stream(0.1)

            beep(freq=210, duration=0.3)
            write_silence(0.025)
            beep(freq=210, duration=0.3)
            write_silence(0.025)


        finally:
            stream.stop()
            stream.close()



# =====================================================================================================================================================================================
# =====================================================================================================================================================================================




# AI画像判定

class PatchCoreDetection:
    def __init__(self,backbone_name, parent, main_app):

        self.main_app = main_app
         

         # 親のパス
        self.parent_dir = Path(__file__).parent.resolve()
        # 学習データのパス
        self.train_path = self.parent_dir / "Train_datas"
        
        
        global num
        self.train_folder_selected = [None]*num

        # global backbone_name
        self.backbone_name = backbone_name
        self.model = PatchCore(backbone_name=self.backbone_name)
        
        # self.train_dataset = StreamingDataset()

        self.test_model_path = [None]*num
        self.test_features_path = [None]*num
        self.image_path_for_size = [None]*num


        self.root = parent
        
        self.size = None


        self.model_loaded = False



    
    
    # 新規で学習実行
    def train_model(self, train_images, size):
        print("トレーニング開始")
        self.Train_status = True
        self.model_loaded = False
        # 毎回StreamingDataset()を初期化
        self.train_dataset = StreamingDataset(size)

        # 指定パスに日時の名前でフォルダ作成
        self.train_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.train_data_folder_path = self.train_path / f"{self.train_time}"
        os.makedirs(self.train_data_folder_path, exist_ok=True)

        # 初期化
        self.model = PatchCore(backbone_name=self.backbone_name)


        # 学習用画像前処理
        self.images = [Image.open(img).convert('RGB').resize(size) for img in train_images]
        for img in self.images:
            self.train_dataset.add_pil_image(img)

        # データローダーの作成
        train_loader = DataLoader(self.train_dataset, batch_size=1, shuffle=True)

        # プログレスバーを起動
        self.progressPopup = ProgressPopup(self.root)
        PROGRESS_STATUS.value = 0
        TOTAL_BATCHES.value = len(train_loader)

        # PatchCoreモデルの学習
        def run_training():

            self.model.fit(train_loader)
            self.root.after(100, lambda: self.save_model(train_images, size))

        # 別スレッドで学習
        progress_thread = threading.Thread(target=run_training, daemon=True)
        progress_thread.start()



    def save_model(self, train_images, size):
        # 学習データの保存

        self.model_path = os.path.join(self.train_data_folder_path, "patchcore_model.pth")
        self.features_path = os.path.join(self.train_data_folder_path, "train_features.pkl")
        # torch.save(self.model.state_dict(), self.model_path)
        torch.save(self.model, self.model_path)
        with open(self.features_path, "wb") as f:
            pickle.dump(self.train_dataset.samples, f)

        self.test_model_path[0] = self.model_path
        self.test_features_path[0] = self.features_path

        # 学習に使用した画像をコピーして保存
        copy_images_folder = os.path.join(self.train_data_folder_path, "train_images")
        os.makedirs(copy_images_folder, exist_ok=True)
        # for img_path in self.training_images:
        #     shutil.copy(img_path, copy_images_folder)
        for i, img_path in enumerate(train_images):
            # 画像を開く
            img = Image.open(img_path)

            # リサイズ（self.size に変更）
            img_resized = img.resize(size, Image.LANCZOS)  # LANCZOSは高品質なリサイズ方法

            # 保存先のファイルパスを作成
            save_path = os.path.join(copy_images_folder, os.path.basename(img_path))
            # 画像を保存
            img_resized.save(save_path)

            if i == 0:
                self.image_path_for_size[0] = save_path

        # self.image_path_for_size
        self.Train_status = False
        print("トレーニング完了")


    # 学習データのアップロード
    def load_already_trained(self,n=0, path=None):
        main_app = self.main_app
        self.model_loaded = False
        
        if path is None:
            self.train_folder_selected[n] = filedialog.askdirectory(initialdir=main_app.train_path, title='フォルダーを選択')

        else:
            self.train_folder_selected[n] = path
            

        if not self.train_folder_selected[n]:
            return False
        
        if self.train_folder_selected[n]:
           # すでにある学習モデルのパスを初期化
            self.test_model_path[n] = None
            self.test_features_path[n] = None

            pth_files = [f for f in os.listdir(self.train_folder_selected[n]) if f.endswith('.pth')]   
            pkl_files = [f for f in os.listdir(self.train_folder_selected[n]) if f.endswith('.pkl')]         
            
            # print(pth_files)

            if pth_files:
                self.test_model_path[n] = os.path.join(self.train_folder_selected[n], pth_files[0])              
            else:
                messagebox.showerror("エラー", "学習データが見つかりません")

            if pkl_files:                
                self.test_features_path[n] = os.path.join(self.train_folder_selected[n], pkl_files[0]) 
            else:
                messagebox.showerror("エラー", "学習データが見つかりません")
        
        
            self.images_folder = os.path.join(self.train_folder_selected[n], 'train_images')

            if os.path.exists(self.images_folder) and os.path.isdir(self.images_folder):
                # 'images'フォルダ内の画像ファイルをリストアップ
                image_files = [f for f in os.listdir(self.images_folder) if f.endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif'))]
                
                if image_files:
                    self.trained_img_paths = [os.path.join(self.images_folder, f) for f in image_files]
                    self.image_path_for_size[n] = self.trained_img_paths[0]
                
                
                else:
                    print('imagesフォルダーに画像ファイルはありません。')
        
        return True




    def load_trained_model(self):
        # 保存されたデータを読み込む
        if self.test_model_path[0] is not None:
            try:
                # self.model=torch.load(self.test_model_path)
                self.model = torch.load(self.test_model_path[0], map_location=torch.device('cpu'))
                with open(self.test_features_path[0], "rb") as f:
                    self.train_dataset.samples = pickle.load(f)
                self.model_loaded = True
            
            except FileNotFoundError:
                messagebox.showerror('エラー', 'エラー')

        else:
            messagebox.showerror('エラー', 'データが読み込めません')


    def run_detection_ready(self, size):
        if not getattr(self, "model_loaded", False):
            self.train_dataset = StreamingDataset(size)
            self.load_trained_model()


    # 異常検知
    def run_anomaly_detection(self, img, size, threshold):

        # 学習モデル読込
        self.run_detection_ready(size)

        if isinstance(img, np.ndarray):
            img_pil = Image.fromarray(img)
        else:
            img_pil = img
        if img_pil.mode != 'RGB':
            img_predict = img_pil.convert('RGB')
        else:
            img_predict = img_pil

        # 解析
        transform = self.train_dataset.transform
        test_tensor = transform(img_predict).unsqueeze(0)
        anomaly_map, score_np = self.model.predict(test_tensor, size)

        # self.score_np = score_np

        # 異常マップの作成
        self.anomaly_map = anomaly_map.squeeze().numpy()
        self.anomaly_map_resized = cv2.resize(self.anomaly_map, size)


        ####################################################################
        # 異常マップ可視化
        ####################################################################
        # 異常マップを0〜255化
        # amap_png = cv2.normalize(
        #     self.anomaly_map_resized,
        #     None,
        #     0,
        #     255,
        #     cv2.NORM_MINMAX
        # ).astype(np.uint8)

        # # ヒートマップ化
        # amap_color = cv2.applyColorMap(amap_png, cv2.COLORMAP_JET)

        # base_rgb = np.array(img_predict)
        # base_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)

        # base = cv2.resize(base_bgr, size)

        # # BGRAやRGB対策
        # if base.ndim == 3 and base.shape[2] == 4:
        #     base = cv2.cvtColor(base, cv2.COLOR_BGRA2BGR)
        # elif base.ndim == 3 and base.shape[2] == 3:
        #     # もし元がRGBならBGRにする必要あり
        #     # すでにBGRならこの行は不要
        #     pass

        # # 重ね合わせ
        # overlay = cv2.addWeighted(base, 0.6, amap_color, 0.4, 0)

        # path_overlay = self.main_app.parent_dir / "amap_overlay.png"
        # cv2.imwrite(str(path_overlay), overlay)

        ####################################################################



        # 最大スコアの取得
        self.max_score = round(float(self.anomaly_map_resized.max()), 2)

        if threshold is not None:
            self.thresholded_map = np.where(self.anomaly_map_resized > threshold, self.anomaly_map_resized, 0)
        else:
            self.thresholded_map = self.anomaly_map_resized

        

# =====================================================================================================================================================================================
# =====================================================================================================================================================================================

    # ダイカスト検査用コード

    def load_trained_model_diecast(self,model_path,feature_path,dataset_id):
        # 保存されたデータを読み込む
        if model_path is not None:
            try:
                # self.model=torch.load(self.test_model_path)
                # self.model = torch.load(model_path, map_location=torch.device('cpu'))
                # model を保存
                setattr(self, f"model_{dataset_id}", torch.load(model_path, map_location=torch.device('cpu')))

                with open(feature_path, "rb") as f:
                    dataset = getattr(self, f"train_dataset_{dataset_id}")
                    dataset.samples = pickle.load(f)
                self.model_loaded = True
            
            except FileNotFoundError:
                messagebox.showerror('エラー', 'エラー')

        else:
            messagebox.showerror('エラー', 'データが読み込めません')


    def run_detection_ready_diecast(self,model_path,feature_path,dataset_id,size):
        attr_name = f"train_dataset_{dataset_id}"
        if not hasattr(self, attr_name):
            dataset = StreamingDataset(size)
            setattr(self, attr_name, dataset)
            self.load_trained_model_diecast(model_path, feature_path,dataset_id)


    # 異常検知
    def run_anomaly_detection_diecast(self,img,model_path,feature_path,dataset_id,size,threshold):
        
        # 学習モデル読込
        self.run_detection_ready_diecast(model_path,feature_path,dataset_id,size)

        dataset = getattr(self, f"train_dataset_{dataset_id}")
        model = getattr(self, f"model_{dataset_id}")
        if isinstance(img, np.ndarray):
            img_pil = Image.fromarray(img)
        else:
            img_pil = img
        if img_pil.mode != 'RGB':
            img_predict = img_pil.convert('RGB')
        else:
            img_predict = img_pil

        # 解析
        transform = dataset.transform
        test_tensor = transform(img_predict).unsqueeze(0)
        anomaly_map,score_np = model.predict(test_tensor,size)


        # 異常マップの作成
        self.anomaly_map = anomaly_map.squeeze().numpy()
        self.anomaly_map_resized = cv2.resize(self.anomaly_map, size)
        # 最大スコアの取得
        self.max_score = round(float(self.anomaly_map_resized.max()), 2)

        if threshold is not None:
            self.thresholded_map = np.where(self.anomaly_map_resized > threshold, self.anomaly_map_resized, 0)
        else:
            self.thresholded_map = self.anomaly_map_resized





# =====================================================================================================================================================================================
# =====================================================================================================================================================================================



# 検査条件設定
class Setting:
    def __init__(self,parent,main_app):
        global num,rows
        

        self.main_app = main_app

        self.setting_ui = tk.Toplevel(parent)
        self.setting_ui.title("検査条件設定")
        self.setting_ui.geometry(f"{num*250+170}x430+100+100")
        self.setting_ui.protocol("WM_DELETE_WINDOW", self.on_close)
        self.setting_ui.lift()
        self.setting_ui.focus_force()
        self.setting_ui.attributes("-topmost", True)

        self.setting_each_frame =  tk.Frame(self.setting_ui)
        self.setting_each_frame.grid(row=0,column=0,sticky="nsew")
        self.setting_ui.grid_rowconfigure(0,weight=1)
        self.setting_ui.grid_columnconfigure(0, weight=1)

        self.setting_each_frame.grid_rowconfigure(0, weight=1)
        
        self.setting_each_frame.grid_columnconfigure(1, weight=1)

        self.setting_all_frame = tk.Frame(self.setting_ui,bg="#EBEBEB",bd=1,width=150)
        self.setting_all_frame.grid(row=0,column=1,padx=4,sticky="ns")

        
        self.setting_all()
        self.setting_each(num,rows)


    def setting_all(self):
        free = tk.Label(self.setting_all_frame,text="",font=("Arial",2,"bold"),bg="#EBEBEB")
        free.grid(row=0,column=0,padx=3,pady=1,sticky="ew")

        ctk.CTkButton(self.setting_all_frame, text="フロー設定",
                      fg_color="#D3D3D3",
                        hover_color="#A9A9A9",
                        border_color="#9C9C9C",
                        border_width=1,
                        text_color="black",
                        corner_radius=6,
                        font=("Arial",15,"bold"),
                        height=50,width = 150,
                        image=self.main_app.icon_flow_tk,compound="left",command=self.main_app.open_chart).grid(row=1,column=0,padx=10,pady=5)

        ctk.CTkButton(self.setting_all_frame, text="画像設定",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),width = 150,
                   image=self.main_app.icon_detail_tk,compound="left",command=self.main_app.detail_set_inspection).grid(row=2,column=0,padx=10,pady=5)

        ctk.CTkButton(self.setting_all_frame, text="突出度比較",fg_color="#D3D3D3",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),height=50,width = 150,
                   command=self.open_prominence_window).grid(row=3,column=0,padx=10,pady=5)

        self.setting_all_frame.grid_rowconfigure(4, weight=1)

        ctk.CTkButton(self.setting_all_frame, text="セット保存",fg_color="#EBEBEB",
                          hover_color="#A9A9A9",
                          border_color="#9C9C9C",
                          border_width=1,
                          text_color="black",
                          corner_radius=6,
                          font=("Arial",15,"bold"),height=50,width = 150,
                   image=self.main_app.icon_write_all_set_tk,compound="left",command=self.main_app.write_all_set).grid(row=5,column=0,padx=5,pady=10)



    def setting_each(self,num,rows):
        

        if not hasattr(self, "inspection_var"):
            self.inspection_var = [
                [
                    tk.DoubleVar(value=0.0) if j == 4 else (tk.DoubleVar(value=100.0) if j < 3 else tk.IntVar(value=0))
                    for j in range(rows)
                ]
                for _ in range(num)
            ]


        name_frame = tk.Frame(self.setting_each_frame,bg="gray",bd=3,width=150)
        name_frame.grid(row=0,column=0,padx=1,pady=1,sticky="ns")
        condition_frame = tk.Frame(self.setting_each_frame,bg="#EBEBEB")
        condition_frame.grid(row=0,column=1,padx=1,pady=1,sticky="nsew")

        label_name_inspection = tk.Label(name_frame,text="",font=("Arial",2,"bold"),bg="gray")
        label_name_inspection.grid(row=0,column=0,padx=3,pady=2,sticky="ew")


        label_each_name = tk.Label(name_frame,text="判定画像ラベル",font=("Arial",12,"bold"),bg="gray",fg="white")
        label_each_name.grid(row=1,column=0,padx=3,pady=15,sticky="ew")
        label_traindata = tk.Label(name_frame,text="学習データ",font=("Arial",14,"bold"),bg="gray",fg="white")
        label_traindata.grid(row=2,column=0,padx=3,pady=15,sticky="ew")
        label_threshold_top = tk.Label(name_frame,text="閾値上",font=("Arial",14,"bold"),bg="gray",fg="white")
        label_threshold_top.grid(row=3,column=0,padx=3,pady=14,sticky="ew")
        label_threshold_bot = tk.Label(name_frame,text="閾値下",font=("Arial",14,"bold"),bg="gray",fg="white")
        label_threshold_bot.grid(row=4,column=0,padx=3,pady=14,sticky="ew")
        label_p_nop = tk.Label(name_frame,text="許容面積",font=("Arial",14,"bold"),bg="gray",fg="white")
        label_p_nop.grid(row=5,column=0,padx=3,pady=14,sticky="ew")
        label_p_area = tk.Label(name_frame,text="許容個数",font=("Arial",14,"bold"),bg="gray",fg="white")
        label_p_area.grid(row=6,column=0,padx=3,pady=14,sticky="ew")
        label_prominence = tk.Label(name_frame,text="突出閾値",font=("Arial",14,"bold"),bg="gray",fg="white")
        label_prominence.grid(row=7,column=0,padx=3,pady=14,sticky="ew")
        


        # ctk.CTkButton(self.setting_each_frame, text="読み込み",font=("Arial",14),corner_radius=6, fg_color="#D3D3D3",text_color="black",
        #                     hover_color="#A9A9A9",border_color="#9C9C9C",border_width=1,width=100).grid(row=0,column=1)

        # ttkフレーム関係の設定
        style = ttk.Style()
        style.configure("Camera.TLabelframe.Label", background="#EBEBEB",font=("Arial",11,"bold"))  
        style.configure("Camera.TLabelframe", background="#EBEBEB") 

        # 初期値
        default_names = [
            "判定画像",
            "判定画像",
            "判定画像",
            "判定画像",
            "判定画像",
        ]

        # Entryと対応するメイン側Label
        target_labels = [
            self.main_app.frame_1_label,
            self.main_app.frame_2_label,
            self.main_app.frame_3_label,
            self.main_app.frame_5_label,
            self.main_app.frame_6_label,
        ]

        self.inspection_name_vars = []
        self.inspection_name_entries = []

        for i in range(num):
            
            each_frame = ttk.LabelFrame(condition_frame,text=f"検査{i+1}",style="Camera.TLabelframe")
            each_frame.grid(row=0, column=i, pady=5, padx=7,)

        
            name_var = tk.StringVar(value=default_names[i])

            entry = ctk.CTkEntry(
                each_frame,
                width=150,
                height=40,
                textvariable=name_var
            )
            entry.grid(row=0, column=0, padx=10, pady=4)

            # 初期値をメイン側Labelにも反映
            target_labels[i].config(text=name_var.get())

            # Entryが書き換わったらメイン側Labelも更新
            name_var.trace_add(
                "write",
                lambda *args, var=name_var, label=target_labels[i]: label.config(text=var.get())
            )

            self.inspection_name_vars.append(name_var)
            self.inspection_name_entries.append(entry)



            ctk.CTkButton(each_frame,text="学習データ選択",fg_color="#D3D3D3",
                            hover_color="#A9A9A9",
                            border_color="#9C9C9C",
                            border_width=1,
                            text_color="black",
                            corner_radius=6,
                            font=("Arial",14,"bold"),height=40,
                    command=lambda idx=i :self.main_app.train_upload_inspection(idx)).grid(row=1,column=0,padx=10,pady=4)


            for j in range(rows):
                var = self.inspection_var[i][j]
                if j < 2 or j == 4:
                    var_box = tk.Spinbox(
                        each_frame,
                        from_=0, to=1000, increment=0.01, width=5, font=("", 20, "bold"), justify="right", validate="key",
                        textvariable=var
                    )

                elif j == 2:
                    var_box = tk.Spinbox(
                        each_frame,
                        from_=0, to=1000000, increment=0.01, width=5, font=("", 20, "bold"), justify="right", validate="key",
                        textvariable=var
                    )

                else:
                    var_box = tk.Spinbox(
                        each_frame,
                        from_=0, to=100, increment=1, width=5, font=("", 20, "bold"), justify="right", validate="key",
                        textvariable=var
                    )

                var_box.grid(row=j + 2, column=0, padx=5, pady=6, sticky="ew")

                var_box.bind("<Button-1>", self.main_app.open_pad)


    def open_prominence_window(self):
        """突出度比較ウィンドウを開く（ロット別グラフ）。"""
        if not hasattr(self, "prominence_window") or \
                not self.prominence_window.win.winfo_exists():
            self.prominence_window = ProminenceWindow(self.setting_ui, self.main_app)
        else:
            self.prominence_window.win.lift()
            self.prominence_window.win.focus_force()

    def apply_threshold_values(self, target_i, values):
        if not hasattr(self, "inspection_var"):
            return

        if target_i < 0 or target_i >= len(self.inspection_var):
            return

        for j, v in enumerate(values):
            if j >= len(self.inspection_var[target_i]):
                break

            self.inspection_var[target_i][j].set(v)

    def apply_threshold_values_all(self, values):

        if not hasattr(self, "inspection_var"):
            return 
        
        for i in range(num): 
            for j in range(rows): 
                try: 
                    v = values[i][j] 
                except IndexError: 
                    continue # 足りなかったらスキップ 
                
                self.inspection_var[i][j].set(v)



    def apply_frame_name_labels(self, name_vars):
        if not hasattr(self, "inspection_name_vars"):
            return 
        
        for i in range(num):
            try:
                name_var = name_vars[i]
            except IndexError: 
                continue # 足りなかったらスキップ 

            self.inspection_name_vars[i].set(name_var)

    def on_close(self):
        # 破棄せず隠す
        self.setting_ui.withdraw()

























# =====================================================================================================================================================================================
# =====================================================================================================================================================================================
# =====================================================================================================================================================================================









# =====================================================================================================================================================================================
# =====================================================================================================================================================================================









# =====================================================================================================================================================================================
# =====================================================================================================================================================================================



if __name__ == "__main__":
    UI()


