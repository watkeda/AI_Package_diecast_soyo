import tkinter as tk
from tkinter import ttk
from utils import PROGRESS_STATUS, TOTAL_BATCHES,PROGRESS_STATUS_2, TOTAL_BATCHES_2
import customtkinter as ctk

class ProgressPopup:
    def __init__(self,parent):

        self.popup = ctk.CTkToplevel(parent) 
        self.popup.title("Training Progress")
        self.popup.geometry("420x80")
        self.popup.lift()
        self.popup.focus_force()
        self.popup.attributes("-topmost", True)

        # 中央カラムを伸ばす
        self.popup.grid_columnconfigure(1, weight=1)

        # 1本目
        self.label_train = ctk.CTkLabel(self.popup, text="データ読み込み")
        self.label_train.grid(row=0, column=0, padx=10, pady=6, sticky="w")

        self.progress_train = ctk.CTkProgressBar(self.popup)
        self.progress_train.grid(row=0, column=1, padx=10, pady=6, sticky="ew")
        self.progress_train.set(0.0)

        self.train_percent = ctk.CTkLabel(self.popup, text="0.0%")
        self.train_percent.grid(row=0, column=2, padx=8, pady=6)

        # 2本目
        self.label_train_2 = ctk.CTkLabel(self.popup, text="学習")
        self.label_train_2.grid(row=1, column=0, padx=10, pady=6, sticky="w")

        self.progress_train_2 = ctk.CTkProgressBar(self.popup)
        self.progress_train_2.grid(row=1, column=1, padx=10, pady=6, sticky="ew")
        self.progress_train_2.set(0.0)

        self.train_2_percent = ctk.CTkLabel(self.popup, text="0.0%")
        self.train_2_percent.grid(row=1, column=2, padx=8, pady=6)

        # 更新ループ
        self.popup.after(100, self.update_progress)

    def update_progress(self):
        if not self.popup.winfo_exists():
            return

        # 0..1 に正規化して set()
        r1 = (PROGRESS_STATUS.value / TOTAL_BATCHES.value) if TOTAL_BATCHES.value > 0 else 0.0
        r1 = max(0.0, min(1.0, r1))
        self.progress_train.set(r1)
        self.train_percent.configure(text=f"{r1*100:.1f}%")

        r2 = (PROGRESS_STATUS_2.value / TOTAL_BATCHES_2.value) if TOTAL_BATCHES_2.value > 0 else 0.0
        r2 = max(0.0, min(1.0, r2))
        self.progress_train_2.set(r2)
        self.train_2_percent.configure(text=f"{r2*100:.1f}%")

        self.popup.update_idletasks()

        if (PROGRESS_STATUS.value < TOTAL_BATCHES.value) or (PROGRESS_STATUS_2.value < TOTAL_BATCHES_2.value):
            self.popup.after(500, self.update_progress)
        else:
            self.popup.destroy()
