"""突出度比較ウィンドウ。

検査条件設定ウィンドウの「突出度比較」ボタンから開く。
ロットごとに画像フォルダを登録し、選択した検査（モデル）で
画像ごとの最大スコア（異常度）と突出度（最大値-中央値）を計算して
1つのグラフに描画する。PNG / CSV 保存もできる。
"""
import csv
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from lot_graph import draw_graph
from prominence import prominence_scores

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


class ProminenceWindow:
    def __init__(self, parent, main_app):
        self.main_app = main_app
        self.groups = []  # [(グループ名, フォルダ), ...]
        self.results = {}  # {グループ名: [row, ...]}
        self.graph_path = None

        self.win = tk.Toplevel(parent)
        self.win.title("突出度比較（ロット別 異常度・突出度）")
        self.win.geometry("1100x900+150+80")
        self.win.lift()
        self.win.focus_force()

        top = tk.Frame(self.win)
        top.pack(fill="x", padx=10, pady=8)

        tk.Label(top, text="使用する検査（モデル）:", font=("Arial", 12, "bold")).pack(side="left")
        self.inspection_var = tk.IntVar(value=0)
        for i in range(5):
            tk.Radiobutton(top, text=f"検査{i + 1}", variable=self.inspection_var,
                           value=i, font=("Arial", 12)).pack(side="left")

        form = tk.Frame(self.win)
        form.pack(fill="x", padx=10, pady=4)
        tk.Label(form, text="グループ名（例: lotA良品）:", font=("Arial", 12)).grid(row=0, column=0, sticky="e")
        self.name_entry = tk.Entry(form, width=24, font=("Arial", 12))
        self.name_entry.grid(row=0, column=1, padx=6)
        tk.Button(form, text="画像フォルダを選択して追加", font=("Arial", 12, "bold"),
                  command=self.add_group).grid(row=0, column=2, padx=6)
        tk.Button(form, text="選択行を削除", font=("Arial", 12),
                  command=self.remove_group).grid(row=0, column=3, padx=6)

        self.listbox = tk.Listbox(self.win, height=5, font=("Arial", 12))
        self.listbox.pack(fill="x", padx=10, pady=4)

        btns = tk.Frame(self.win)
        btns.pack(fill="x", padx=10, pady=4)
        self.run_btn = tk.Button(btns, text="グラフ描画", font=("Arial", 14, "bold"),
                                 command=self.run)
        self.run_btn.pack(side="left", padx=4)
        tk.Button(btns, text="PNG保存", font=("Arial", 12),
                  command=self.save_png).pack(side="left", padx=4)
        tk.Button(btns, text="CSV保存", font=("Arial", 12),
                  command=self.save_csv).pack(side="left", padx=4)
        self.status = tk.Label(btns, text="", font=("Arial", 12))
        self.status.pack(side="left", padx=10)

        self.canvas_label = tk.Label(self.win)
        self.canvas_label.pack(fill="both", expand=True, padx=10, pady=6)
        self._photo = None

    # ---------- グループ管理 ----------
    def add_group(self):
        folder = filedialog.askdirectory(title="画像フォルダを選択", parent=self.win)
        if not folder:
            return
        name = self.name_entry.get().strip() or os.path.basename(folder.rstrip("/"))
        if any(n == name for n, _ in self.groups):
            messagebox.showwarning("注意", f"グループ名「{name}」は既にあります", parent=self.win)
            return
        self.groups.append((name, folder))
        self.listbox.insert("end", f"{name}  ←  {folder}")
        self.name_entry.delete(0, "end")

    def remove_group(self):
        sel = self.listbox.curselection()
        if not sel:
            return
        del self.groups[sel[0]]
        self.listbox.delete(sel[0])

    # ---------- 計算と描画 ----------
    def _analyze(self, inspection_id, folder):
        app = self.main_app
        det = app.patchcore_detection
        size = app.get_inspection_size(inspection_id)
        rows = []
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(IMAGE_EXTS):
                continue
            img = Image.open(os.path.join(folder, name)).convert("RGB").resize(size)
            det.run_anomaly_detection_diecast(
                img, det.test_model_path[inspection_id],
                det.test_features_path[inspection_id], inspection_id, size, None)
            amap = np.asarray(det.anomaly_map_resized, dtype=np.float64)
            h, w = amap.shape[:2]
            my, mx = int(h * 0.035), int(w * 0.01)  # 検査時と同じ端除外
            inner = amap[my:h - my, mx:w - mx] if my * 2 < h and mx * 2 < w else amap
            row = prominence_scores(inner)
            row["file"] = name
            rows.append(row)
        return rows

    def run(self):
        if not self.groups:
            messagebox.showwarning("注意", "先に画像フォルダを追加してください", parent=self.win)
            return
        inspection_id = self.inspection_var.get()
        det = self.main_app.patchcore_detection
        if not det.test_model_path[inspection_id]:
            messagebox.showerror(
                "エラー",
                f"検査{inspection_id + 1}の学習データが選択されていません。\n"
                "検査条件設定で学習データを選択してから実行してください。",
                parent=self.win)
            return
        self.run_btn.config(state="disabled")
        self.status.config(text="計算中…")

        def work():
            try:
                results = {}
                for name, folder in self.groups:
                    results[name] = self._analyze(inspection_id, folder)
                # 閾値は検査条件設定の現在値を使う
                vars_ = self.main_app.setting.inspection_var[inspection_id]
                t_high = float(vars_[0].get())
                t_prom = float(vars_[4].get()) if len(vars_) > 4 else 0.0
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "prominence_graph.png")
                draw_graph(results, path,
                           t_high=t_high if t_high > 0 else None,
                           t_prominence=t_prom if t_prom > 0 else None)
                self.results = results
                self.graph_path = path
                self.win.after(0, self._show_graph)
            except Exception as e:
                self.win.after(0, lambda: self._failed(e))

        threading.Thread(target=work, daemon=True).start()

    def _show_graph(self):
        img = Image.open(self.graph_path)
        img.thumbnail((1060, 620))
        self._photo = ImageTk.PhotoImage(img)
        self.canvas_label.config(image=self._photo)
        counts = " / ".join(f"{n}:{len(r)}枚" for n, r in self.results.items())
        self.status.config(text=f"完了（{counts}）")
        self.run_btn.config(state="normal")

    def _failed(self, e):
        self.status.config(text="")
        self.run_btn.config(state="normal")
        messagebox.showerror("エラー", f"計算に失敗しました: {e}", parent=self.win)

    # ---------- 保存 ----------
    def save_png(self):
        if not self.graph_path or not os.path.exists(self.graph_path):
            messagebox.showwarning("注意", "先にグラフ描画してください", parent=self.win)
            return
        path = filedialog.asksaveasfilename(
            title="PNG保存", defaultextension=".png",
            filetypes=[("PNG", "*.png")], parent=self.win)
        if path:
            Image.open(self.graph_path).save(path)
            self.status.config(text=f"保存しました: {path}")

    def save_csv(self):
        if not self.results:
            messagebox.showwarning("注意", "先にグラフ描画してください", parent=self.win)
            return
        path = filedialog.asksaveasfilename(
            title="CSV保存", defaultextension=".csv",
            filetypes=[("CSV", "*.csv")], parent=self.win)
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["group", "file", "max", "median", "mad", "prominence", "robust_z"])
            for name, rows in self.results.items():
                for r in rows:
                    w.writerow([name, r["file"], r["max"], r["median"], r["mad"],
                                r["prominence"], r["robust_z"]])
        self.status.config(text=f"保存しました: {path}")
