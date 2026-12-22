import customtkinter as ctk
from tkinter import filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image
from tkinter import ttk
import cv2
import tempfile
import shutil
from pathlib import Path
import os


class Threshold:
    def __init__(self, parent, main_app):
        self.main_app = main_app

        # =========================
        # 閾値計算用データ保持
        # =========================
        # 今回は「resize後の anomaly_map_resized の画素スコア」に統一する。
        # T_low用は全画素を保持せず、固定乱数でサンプリングしたスコアだけ保持する。
        self.threshold_map_score_samples = []  # list[np.ndarray]

        # T_high用：各画像の anomaly_map_resized 上位X%平均を1値ずつ保持する。
        # T_high = mean(good_top_values) + 3 * std(good_top_values)
        self.good_top_values = []

        # 面積計算用：anomaly_map_resized 全体はメモリ保持せず、一時npyとして保存する。
        self.temp_dir = Path(tempfile.mkdtemp(prefix="patchcore_threshold_"))
        self.good_map_paths = []
        self.original_image_paths = []
        self.source_names = []
        self.good_blob_areas = []

        # サンプル確認ウィンドウ用
        self.sample_view_win = None
        self.sample_view_index = 0

        self.threshold_sample_count = 0

        # 固定乱数。毎回同じ良品データなら同じサンプリング結果になる。
        self.rng = np.random.default_rng(0)

        # サンプリング設定
        self.sample_ratio = 0.10     # 各画像の10%
        self.min_sample = 50000      # 最低5万点
        self.max_sample = 150000     # 最大15万点

        # 画像端の除外設定
        # 画素スコア計算(T_low/T_high)と面積計算では、上下左右それぞれ端から~%を無視する。
        self.edge_ignore_ratio_x = 0.015
        self.edge_ignore_ratio_y = 0.03


        # 計算結果
        self.t_low = None
        self.t_high = None
        self.area_threshold = None

        self.open_threshold_popup(parent)

    # =========================
    # ポップアップ作成
    # =========================
    def open_threshold_popup(self, parent):
        if hasattr(self, "th_win") and self.th_win is not None and self.th_win.winfo_exists():
            self.th_win.lift()
            self.th_win.focus_force()
            self.th_win.attributes("-topmost", True)
            return

        self.th_win = ctk.CTkToplevel(parent)
        self.th_win.title("閾値決定")
        self.th_win.geometry("1200x930")
        self.th_win.lift()
        self.th_win.focus_force()
        self.th_win.attributes("-topmost", True)
        # self.th_win.after(10, self.th_win.grab_set)

        left_frame = ctk.CTkFrame(self.th_win, width=300, fg_color="#EBEBEB")
        left_frame.pack(side="left", fill="y")

        right_frame = ctk.CTkFrame(self.th_win)
        right_frame.pack(side="right", fill="both", expand=True)

        self.btn_upload_good = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="学習データアップロード",
            width=200,
            command=self.load_already_trained
        )
        self.btn_upload_good.pack(padx=15, pady=(20, 5))

        self.btn_start_camera = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="判定開始（カメラ）",
            width=200,
            command=self.start_inspection_camera_mode
        )
        self.btn_start_camera.pack(pady=5)

        self.btn_start_upload_pic = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="判定開始（アップロード）",
            width=200,
            command=self.start_inspection_upload_mode
        )
        self.btn_start_upload_pic.pack(pady=5)

        ctk.CTkLabel(left_frame, text="T_low パーセンタイル（例: 99.9）").pack(pady=(20, 3))
        self.entry_percentile = ctk.CTkEntry(left_frame, width=120, justify="right")
        self.entry_percentile.insert(0, "99.99")
        self.entry_percentile.pack(pady=3)

        ctk.CTkLabel(left_frame, text="T_high 上位割合（%）").pack(pady=(10, 5))
        self.entry_top_percent = ctk.CTkEntry(left_frame, width=120, justify="right")
        self.entry_top_percent.insert(0, "0.01")
        self.entry_top_percent.pack(pady=3)

        ctk.CTkLabel(left_frame, text="面積 外れ値除外割合（%）").pack(pady=(10, 3))
        self.entry_area_trim_percent = ctk.CTkEntry(left_frame, width=120, justify="right")
        self.entry_area_trim_percent.insert(0, "1")
        self.entry_area_trim_percent.pack(pady=3)

        ctk.CTkLabel(left_frame, text="画像端除外: 上下左右10%").pack(pady=(6, 3))

        self.btn_calc_threshold = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="閾値計算",
            width=200,
            command=self.calculate_threshold_from_list
        )
        self.btn_calc_threshold.pack(pady=(10, 5))

        self.btn_set_threshold = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="設定する",
            width=200,
            command=self.set_threshold_values_to_main_app
        )
        self.btn_set_threshold.pack(pady=5)

        self.btn_show_over_scores = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="T_low以上ブロブ一覧",
            width=200,
            command=self.show_over_threshold_table
        )
        self.btn_show_over_scores.pack(pady=5)

        self.btn_sample_viewer = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="サンプル確認/削除",
            width=200,
            command=self.open_sample_viewer
        )
        self.btn_sample_viewer.pack(pady=5)

        self.btn_clear_scores = ctk.CTkButton(
            left_frame,
            fg_color="#D3D3D3", hover_color="#A9A9A9", border_color="#9C9C9C", border_width=1,
            text_color="black", corner_radius=6,
            text="データクリア",
            width=200,
            command=self.clear_threshold_data
        )
        self.btn_clear_scores.pack(pady=5)

        self.lbl_sample_count = ctk.CTkLabel(left_frame, text="画像枚数: 0")
        self.lbl_sample_count.pack(pady=(10, 3), padx=10)

        self.lbl_score_count = ctk.CTkLabel(left_frame, text="保持サンプルスコア数: 0")
        self.lbl_score_count.pack(pady=3, padx=10)

        self.lbl_top_value_count = ctk.CTkLabel(left_frame, text="T_high用代表値数: 0")
        self.lbl_top_value_count.pack(pady=3, padx=10)

        self.lbl_map_path_count = ctk.CTkLabel(left_frame, text="保存マップ数: 0")
        self.lbl_map_path_count.pack(pady=3, padx=10)

        self.lbl_blob_area_count = ctk.CTkLabel(left_frame, text="面積計算対象ブロブ数: 0")
        self.lbl_blob_area_count.pack(pady=3, padx=10)

        self.lbl_threshold_result = ctk.CTkLabel(
            left_frame,
            text="計算結果: -",
            justify="left"
        )
        self.lbl_threshold_result.pack(pady=(10, 3), padx=10)

        # 右側ヒストグラム
        self.fig, self.ax = plt.subplots(figsize=(7, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        self.update_histogram()

        self.th_win.protocol("WM_DELETE_WINDOW", self.close)

    # =========================
    # 学習データアップロード
    # =========================
    def load_already_trained(self):
        main_app = self.main_app

        self.th_win.attributes("-topmost", False)
        self.th_win.update_idletasks()
        
        try:
            main_app.train_upload()
        finally:
            # ファイル選択後、閾値決定ウィンドウを元に戻す
            if self.th_win.winfo_exists():
                self.th_win.lift()
                self.th_win.focus_force()
                self.th_win.attributes("-topmost", True)
                

        messagebox.showinfo("確認", "学習済みデータを読み込みました", parent=self.th_win)

    # =========================
    # 共通：1画像分の結果を追加
    # =========================
    def add_current_detection_result(self, original_image=None, source_name=None):
        """
        run_anomaly_detection() 実行後、patchcore_detection.anomaly_map_resized を取得して、
        T_low/T_high/面積計算用データとして追加する。

        方針メモ：
            - T_low: anomaly_map_resized の画素スコアを固定乱数でサンプリングして算出
            - T_high: anomaly_map_resized の上位X%平均を画像ごとに1値保存し、平均+3σ
            - 面積: anomaly_map_resized を npy 保存し、T_low/T_high計算後に読み出して上位外れ値除外後の平均+3σ
        """
        det = self.main_app.patchcore_detection

        if hasattr(det, "anomaly_map_resized") and det.anomaly_map_resized is not None:
            amap = np.asarray(det.anomaly_map_resized, dtype=np.float32)
        elif hasattr(det, "anomaly_map") and det.anomaly_map is not None:
            raw_map = np.asarray(det.anomaly_map, dtype=np.float32)
            amap = cv2.resize(raw_map, self.main_app.size)
        else:
            messagebox.showerror("エラー", "anomaly_map / anomaly_map_resized が取得できません", parent=self.th_win)
            return False

        if amap.ndim != 2:
            messagebox.showerror("エラー", f"anomaly_map が2次元ではありません: shape={amap.shape}", parent=self.th_win)
            return False

        # 念のためNaN/Infを除去できる形にしておく
        amap = np.nan_to_num(amap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        # T_low用：固定乱数サンプリング
        sampled_scores = self.sample_map_scores(amap)
        self.threshold_map_score_samples.append(sampled_scores)

        # T_high用：画像ごとの上位X%平均
        # こちらも画像端10%を除外した中央領域だけを対象にする。
        valid_region = self.get_inner_region(amap)
        top_mean = self.calc_top_percent_mean(valid_region.ravel())
        self.good_top_values.append(top_mean)

        # サンプルNo
        sample_no = self.threshold_sample_count + 1

        # 確認用：元画像を保存
        if original_image is None:
            original_image = getattr(self.main_app, "test_image", None)
        original_path = self.temp_dir / f"original_{sample_no:04d}.png"
        self.save_original_image_for_preview(original_image, original_path)
        self.original_image_paths.append(original_path)
        self.source_names.append(str(source_name) if source_name else f"sample_{sample_no:04d}")

        # 面積用：resize後マップをnpyで保存
        map_path = self.temp_dir / f"good_map_{sample_no:04d}.npy"
        np.save(map_path, amap)
        self.good_map_paths.append(map_path)

        self.threshold_sample_count += 1
        self.update_count_labels()
        self.update_histogram()
        return True

    def save_original_image_for_preview(self, image, save_path):
        """確認用に元画像をRGB PNGとして保存する。"""
        try:
            arr = self.image_to_rgb_array(image)
            if arr is None:
                arr = np.zeros((self.main_app.size[1], self.main_app.size[0], 3), dtype=np.uint8)

            # main_app.size は (width, height) 想定
            if arr.shape[1] != self.main_app.size[0] or arr.shape[0] != self.main_app.size[1]:
                arr = cv2.resize(arr, self.main_app.size)

            Image.fromarray(arr).save(save_path)
        except Exception as e:
            print(f"元画像保存エラー: {e}")

    def image_to_rgb_array(self, image):
        """PIL / numpy(BGR,RGB,BGRA,GRAY) を表示用RGB配列に変換する。"""
        if image is None:
            return None

        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"))

        arr = np.asarray(image)
        if arr.ndim == 2:
            return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)

        if arr.ndim == 3:
            if arr.shape[2] == 4:
                return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGRA2RGB)
            if arr.shape[2] == 3:
                # アップロード画像はRGB、OpenCV由来画像はBGRの可能性がある。
                # ここでは表示用の破綻を避けるため、そのままRGB扱いにする。
                return arr.astype(np.uint8)

        return None

    def invalidate_threshold_results(self):
        """サンプル削除後など、計算済み閾値が古くなる場合に結果をクリアする。"""
        self.t_low = None
        self.t_high = None
        self.area_threshold = None
        self.good_blob_areas = []
        self.lbl_threshold_result.configure(text="計算結果: -（データ変更後、再計算してください）")

    def get_inner_region(self, amap):
        """上下左右それぞれ端から edge_ignore_ratio 分を除外した中央領域を返す。"""
        arr = np.asarray(amap)
        if arr.ndim < 2:
            return arr

        h, w = arr.shape[:2]
        margin_y = int(h * self.edge_ignore_ratio_y)
        margin_x = int(w * self.edge_ignore_ratio_x)

        # 小さい画像でも空にならないように保険を入れる
        if margin_y * 2 >= h or margin_x * 2 >= w:
            return arr

        return arr[margin_y:h - margin_y, margin_x:w - margin_x]

    def make_inner_valid_mask(self, amap):
        """面積計算用。画像端edge_ignore_ratioを除外した中央だけTrueのマスクを作る。"""
        arr = np.asarray(amap)
        h, w = arr.shape[:2]
        mask = np.zeros((h, w), dtype=bool)

        margin_y = int(h * self.edge_ignore_ratio_y)
        margin_x = int(w * self.edge_ignore_ratio_x)

        if margin_y * 2 >= h or margin_x * 2 >= w:
            mask[:, :] = True
        else:
            mask[margin_y:h - margin_y, margin_x:w - margin_x] = True

        return mask

    def sample_map_scores(self, amap):
        """T_low用に、resize後マップの画素スコアを固定乱数で一部サンプリングする。"""
        # 画像端10%を除外した中央領域だけをT_low計算対象にする。
        valid_region = self.get_inner_region(amap)
        scores = np.asarray(valid_region, dtype=np.float32).ravel()
        total = scores.size

        sample_n = int(total * self.sample_ratio)
        sample_n = max(self.min_sample, sample_n)
        sample_n = min(self.max_sample, sample_n, total)

        idx = self.rng.choice(total, size=sample_n, replace=False)
        return scores[idx].astype(np.float32, copy=True)

    def get_sampled_scores_array(self):
        """保持しているサンプリング済みスコアを1本のnumpy配列にする。"""
        if len(self.threshold_map_score_samples) == 0:
            return np.array([], dtype=np.float32)
        return np.concatenate(self.threshold_map_score_samples).astype(np.float32, copy=False)

    def calc_top_percent_mean(self, scores):
        """1画像内の上位X%スコア平均を返す。"""
        try:
            top_percent = float(self.entry_top_percent.get())
        except Exception:
            top_percent = 0.1

        if top_percent <= 0:
            top_percent = 0.1
        if top_percent > 100:
            top_percent = 100

        scores = np.asarray(scores, dtype=np.float32).ravel()
        if scores.size == 0:
            return 0.0

        k = max(1, int(np.ceil(scores.size * top_percent / 100.0)))
        # np.sortより軽い。上位k個だけ取り出す。
        top_scores = np.partition(scores, -k)[-k:]
        return float(np.mean(top_scores))

    def update_count_labels(self):
        sampled_count = int(sum(arr.size for arr in self.threshold_map_score_samples))
        self.lbl_sample_count.configure(text=f"画像枚数: {self.threshold_sample_count}")
        self.lbl_score_count.configure(text=f"保持サンプルスコア数: {sampled_count}")
        self.lbl_top_value_count.configure(text=f"T_high用代表値数: {len(self.good_top_values)}")
        self.lbl_map_path_count.configure(text=f"保存マップ数: {len(self.good_map_paths)}")
        self.lbl_blob_area_count.configure(text=f"面積計算対象ブロブ数: {len(self.good_blob_areas)}")

    # =========================
    # カメラ画像を1回解析して追加
    # =========================
    def start_inspection_camera_mode(self):
        main_app = self.main_app

        if not main_app.camera.cameras:
            messagebox.showerror("エラー", "カメラを接続してください", parent=self.th_win)
            return

        if main_app.test_image is None:
            messagebox.showerror("エラー", "テスト画像がありません", parent=self.th_win)
            return

        if main_app.patchcore_detection.train_folder_selected[0] is None:
            messagebox.showerror("エラー", "学習データが見つかりません", parent=self.th_win)
            return

        main_app.get_entry_score(main_app.spin_var_high, main_app.spin_var_low,
                                 main_app.spin_var_area, main_app.spin_var_count)
        main_app.patchcore_detection.run_anomaly_detection(main_app.test_image, main_app.size, main_app.t_low)

        self.add_current_detection_result(original_image=main_app.test_image, source_name="camera")

    # =========================
    # アップロード画像を1回解析して追加
    # =========================
    def start_inspection_upload_mode(self):
        main_app = self.main_app

        if main_app.patchcore_detection.train_folder_selected[0] is None:
            messagebox.showerror("エラー", "学習データが見つかりません", parent=self.th_win)
            return

        try:
            self.th_win.attributes("-topmost", False)
        except Exception:
            pass

        test_file_paths = filedialog.askopenfilenames(
            
            parent=self.th_win,
            title="Select Image Files",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.gif *.bmp")]
        )

        try:
            self.th_win.lift()
            self.th_win.focus_force()
        except Exception:
            pass

        if not test_file_paths:
            return

        for file_path in test_file_paths:
            image_resized = Image.open(file_path).convert('RGB').resize(main_app.size)
            image_array = np.array(image_resized)
            test_image = Image.fromarray(image_array)

            main_app.get_entry_score(main_app.spin_var_high, main_app.spin_var_low,
                                     main_app.spin_var_area, main_app.spin_var_count)
            main_app.patchcore_detection.run_anomaly_detection(test_image, main_app.size, main_app.t_low)

            self.add_current_detection_result(original_image=image_resized, source_name=os.path.basename(file_path))

    # =========================
    # ヒストグラム更新
    # =========================
    def update_histogram(self):
        self.ax.clear()

        scores = self.get_sampled_scores_array()
        if scores.size == 0:
            self.ax.set_title("Sampled Map Score Histogram")
            self.ax.set_xlabel("score")
            self.ax.set_ylabel("count")
            self.canvas.draw()
            return

        self.ax.hist(scores, bins=100)
        self.ax.set_title("Sampled Map Score Histogram")
        self.ax.set_xlabel("score")
        self.ax.set_ylabel("count")
        self.ax.grid(True, alpha=0.3)

        try:
            p = float(self.entry_percentile.get())
            if 0 < p <= 100:
                th = round(float(np.percentile(scores, p)), 2)
                self.ax.axvline(th, linestyle="--", linewidth=2, label=f"T_low {p:.2f}%: {th:.2f}")
        except Exception:
            pass

        if self.t_high is not None:
            self.ax.axvline(self.t_high, linestyle=":", linewidth=2, label=f"T_high: {self.t_high:.2f}")

        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend()

        self.canvas.draw()
        self.th_win.update_idletasks()

    # =========================
    # T_low / T_high / 面積閾値 計算
    # =========================
    def calculate_threshold_from_list(self):
        scores = self.get_sampled_scores_array()
        if scores.size == 0:
            messagebox.showwarning("注意", "先にスコアを追加してください", parent=self.th_win)
            return

        try:
            p = float(self.entry_percentile.get())
        except ValueError:
            messagebox.showerror("エラー", "T_lowのパーセンタイルは数値で入力してください", parent=self.th_win)
            return

        if not (0 < p <= 100):
            messagebox.showerror("エラー", "T_lowのパーセンタイルは0～100の間で入力してください", parent=self.th_win)
            return

        try:
            area_trim_p = float(self.entry_area_trim_percent.get())
        except ValueError:
            messagebox.showerror("エラー", "面積の外れ値除外割合は数値で入力してください", parent=self.th_win)
            return

        if not (0 <= area_trim_p < 100):
            messagebox.showerror("エラー", "面積の外れ値除外割合は0以上100未満で入力してください", parent=self.th_win)
            return

        # T_low：resize後マップ画素スコアのサンプリング分布から指定パーセンタイル
        self.t_low = float(np.percentile(scores, p))

        # T_high：各良品画像のresize後マップ上位X%平均の分布から mean + 3σ
        top_values = np.array(self.good_top_values, dtype=np.float32)
        if top_values.size == 0:
            messagebox.showwarning("注意", "T_high用の代表値がありません", parent=self.th_win)
            return

        top_mean = float(np.mean(top_values))
        top_std = float(np.std(top_values, ddof=1)) if top_values.size >= 2 else 0.0
        base_high = top_mean + 3.0 * top_std

        safety_factor = 1.2
        self.t_high = base_high * safety_factor

        # 面積閾値：npy保存したresize後マップを読み出して、方法Bで面積を集める。
        self.good_blob_areas = self.collect_blob_areas(self.t_low, self.t_high)

        if len(self.good_blob_areas) > 0:
            area_arr = np.array(self.good_blob_areas, dtype=np.float32)
            self.area_threshold, area_base_count, area_cut_value = self.calc_area_threshold_trimmed_3sigma(
                area_arr,
                area_trim_p
            )
            area_text = f"{self.area_threshold:.1f}"
        else:
            self.area_threshold = None
            area_base_count = 0
            area_cut_value = None
            area_text = "算出不可（ブロブなし）"

        over_count = int(np.sum(scores > self.t_low))

        self.lbl_threshold_result.configure(
            text=(
                f"計算結果:\n"
                f"T_low: {self.t_low:.2f}  ({p:.2f}%点 / 端10%除外後のサンプリング画素)\n"
                f"T_high: {self.t_high:.2f}  (上位{self.get_top_percent_for_text():.3g}%平均の平均+3σ（＋安全率1.2倍）)\n"
                f"面積閾値: {area_text}  (上位{area_trim_p:.1f}%除外後の平均+3σ)\n"
                f"T_low超過サンプル数: {over_count}\n"
                f"面積計算対象ブロブ数: {len(self.good_blob_areas)}\n"
                f"3σ計算使用ブロブ数: {area_base_count}"
            )
        )

        self.update_count_labels()
        self.update_histogram()

    def calc_area_threshold_trimmed_3sigma(self, area_arr, trim_upper_percent):
        """
        面積閾値を「上位外れ値を除外した平均+3σ」で計算する。

        trim_upper_percent=3 の場合：
            1. 面積値の97%点をカット値にする
            2. 97%点以下のブロブだけを通常分布側として残す
            3. 残った面積値に対して mean + 3 * std を計算する

        戻り値:
            area_threshold, 使用したブロブ数, カット値
        """
        areas = np.asarray(area_arr, dtype=np.float32).ravel()
        areas = areas[np.isfinite(areas)]
        if areas.size == 0:
            return None, 0, None

        trim_upper_percent = float(trim_upper_percent)
        trim_upper_percent = max(0.0, min(trim_upper_percent, 99.999))

        # 上位trim_upper_percent%を除外するための境界。
        # 例：3%除外 → 97%点以下を使う。
        keep_percentile = 100.0 - trim_upper_percent
        cut_value = float(np.percentile(areas, keep_percentile))

        base = areas[areas <= cut_value]
        if base.size == 0:
            base = areas

        mean_area = float(np.mean(base))
        std_area = float(np.std(base, ddof=1)) if base.size >= 2 else 0.0
        area_threshold = mean_area + 3.0 * std_area

        return float(area_threshold), int(base.size), cut_value

    def get_top_percent_for_text(self):
        try:
            v = float(self.entry_top_percent.get())
        except Exception:
            v = 0.1
        return v

    def iter_saved_maps(self):
        """保存済みnpyマップを1枚ずつ読み込む。"""
        for path in self.good_map_paths:
            try:
                amap = np.load(path).astype(np.float32, copy=False)
            except Exception:
                continue
            if amap.ndim == 2:
                yield amap

    def collect_blob_areas(self, t_low, t_high):
        """
        方法B：面積閾値計算用のブロブ面積を集める。

        1. resize後の anomaly_map 上で T_low以上を二値化する。
        2. そのT_low以上マスクからブロブを作る。
        3. 各ブロブ内の最大スコアを確認する。
        4. 最大スコアがT_high以上のブロブは、高スコアルートで扱うため面積統計から除外する。
        5. 最大スコアがT_high未満のブロブだけ、面積閾値計算の対象にする。
        """
        areas = []

        for amap in self.iter_saved_maps():
            # 面積計算も画像端10%を除外した中央領域だけを対象にする。
            valid_mask = self.make_inner_valid_mask(amap)
            mask = ((amap >= t_low) & valid_mask).astype(np.uint8)
            mask_u8 = mask * 255

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

            for label_idx in range(1, num_labels):
                area = int(stats[label_idx, cv2.CC_STAT_AREA])
                if area <= 0:
                    continue

                blob_scores = amap[labels == label_idx]
                if blob_scores.size == 0:
                    continue

                blob_max = float(np.max(blob_scores))

                if t_high is not None and blob_max >= t_high:
                    continue

                areas.append(area)

        return areas

    # =========================
    # 計算結果をメインUIへ反映
    # =========================
    def set_threshold_values_to_main_app(self):
        main_app = self.main_app

        """計算済みのT_low / T_high / 面積閾値をメイン画面のspin_varへセットする。"""
        if self.t_low is None or self.t_high is None or self.area_threshold is None:
            messagebox.showwarning(
                "注意",
                "先に閾値計算を実行してください。",
                parent=self.th_win
            )
            return

        try:
            # 小数の桁は、画面表示・既存入力欄に合わせてここで整える。
            low_text = f"{self.t_low:.2f}"
            high_text = f"{self.t_high:.2f}"
            area_text = f"{self.area_threshold:.1f}"

            self.main_app.spin_var_high.set(high_text)
            self.main_app.spin_var_low.set(low_text)
            self.main_app.spin_var_area.set(area_text)

            # threshold_values_inspection = [[
            #     round(self.t_high, 2),
            #     round(self.t_low, 2),
            #     round(self.area_threshold, 2)
            # ]]
            # main_app.setting.apply_threshold_values(threshold_values_inspection)

            messagebox.showinfo(
                "設定完了",
                f"閾値を設定しました。\n"
                f"T_low: {low_text}\n"
                f"T_high: {high_text}\n"
                f"面積: {area_text}",
                parent=self.th_win
            )
        except AttributeError as e:
            messagebox.showerror(
                "エラー",
                f"メインUI側の変数が見つかりません。\n{e}",
                parent=self.th_win
            )
        except Exception as e:
            messagebox.showerror(
                "エラー",
                f"閾値の設定に失敗しました。\n{e}",
                parent=self.th_win
            )

    # =========================
    # 超過データ閲覧
    # =========================
    def show_over_threshold_table(self):
        """T_low以上の領域をブロブ単位で一覧表示する。"""
        scores = self.get_sampled_scores_array()
        if scores.size == 0:
            messagebox.showwarning("注意", "先にスコアを追加してください", parent=self.th_win)
            return

        if len(self.good_map_paths) == 0:
            messagebox.showwarning("注意", "面積計算用の anomaly_map がありません", parent=self.th_win)
            return

        try:
            p = float(self.entry_percentile.get())
        except ValueError:
            messagebox.showerror("エラー", "T_lowのパーセンタイルは数値で入力してください", parent=self.th_win)
            return

        if not (0 < p <= 100):
            messagebox.showerror("エラー", "T_lowのパーセンタイルは0～100の間で入力してください", parent=self.th_win)
            return

        # 計算済みのT_lowがあればそれを使う。未計算なら現在の入力パーセンタイルから仮計算する。
        if self.t_low is not None:
            th = float(self.t_low)
        else:
            th = float(np.percentile(scores, p))

        blob_rows = self.collect_over_low_blob_rows(th)

        if len(blob_rows) == 0:
            messagebox.showinfo("結果", "T_low以上のブロブはありません", parent=self.th_win)
            return

        blob_rows.sort(key=lambda row: row["max_score"], reverse=True)

        win = ctk.CTkToplevel(self.th_win)
        win.title("T_low以上ブロブ一覧")
        win.geometry("760x520")

        frame = ctk.CTkFrame(win)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        columns = ("image_no", "area", "max_score", "mean_score", "route")
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=20)

        tree.heading("image_no", text="画像No")
        tree.heading("area", text="面積")
        tree.heading("max_score", text="最大スコア")
        tree.heading("mean_score", text="平均スコア")
        tree.heading("route", text="扱い")

        tree.column("image_no", width=90, anchor="center")
        tree.column("area", width=120, anchor="center")
        tree.column("max_score", width=140, anchor="center")
        tree.column("mean_score", width=140, anchor="center")
        tree.column("route", width=210, anchor="center")
        tree.pack(fill="both", expand=True)

        for row in blob_rows:
            tree.insert(
                "",
                "end",
                values=(
                    row["image_no"],
                    row["area"],
                    f"{row['max_score']:.2f}",
                    f"{row['mean_score']:.2f}",
                    row.get("route", ""),
                )
            )

        over_sample_count = int(np.sum(scores > th))
        total_area = int(sum(row["area"] for row in blob_rows))

        lbl = ctk.CTkLabel(
            win,
            text=(
                f"T_low: {th:.2f} / "
                f"T_low超過サンプル数: {over_sample_count} / "
                f"ブロブ数(端10%除外後): {len(blob_rows)} / "
                f"面積合計: {total_area}"
            )
        )
        lbl.pack(pady=(10, 0))

    def collect_over_low_blob_rows(self, t_low):
        """T_low以上の連結成分を、一覧表示用の行データとして返す。"""
        rows = []

        for image_idx, path in enumerate(self.good_map_paths, start=1):
            try:
                amap = np.load(path).astype(np.float32, copy=False)
            except Exception:
                continue

            if amap.ndim != 2:
                continue

            # 一覧表示も画像端10%を除外した領域だけでブロブ化する。
            valid_mask = self.make_inner_valid_mask(amap)
            mask = ((amap >= t_low) & valid_mask).astype(np.uint8)
            mask_u8 = mask * 255

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

            for label_idx in range(1, num_labels):
                area = int(stats[label_idx, cv2.CC_STAT_AREA])
                if area <= 0:
                    continue

                blob_scores = amap[labels == label_idx]
                if blob_scores.size == 0:
                    continue

                max_score = float(np.max(blob_scores))
                if self.t_high is not None and max_score >= self.t_high:
                    route = "高スコアルート"
                elif self.t_high is not None:
                    route = "面積計算対象"
                else:
                    route = "未計算"

                rows.append({
                    "image_no": image_idx,
                    "area": area,
                    "max_score": max_score,
                    "mean_score": float(np.mean(blob_scores)),
                    "route": route,
                })

        return rows

    # =========================
    # サンプル画像確認 / 個別削除
    # =========================
    def open_sample_viewer(self):
        if len(self.good_map_paths) == 0:
            messagebox.showwarning("注意", "確認できるサンプルがありません", parent=self.th_win)
            return

        self.sample_view_index = min(self.sample_view_index, len(self.good_map_paths) - 1)

        win = ctk.CTkToplevel(self.th_win)
        win.title("サンプル確認/削除")
        win.geometry("1100x760")
        self.sample_view_win = win

        control_frame = ctk.CTkFrame(win)
        control_frame.pack(fill="x", padx=10, pady=8)

        ctk.CTkLabel(control_frame, text="サンプルNo").pack(side="left", padx=(8, 4))
        self.entry_sample_no = ctk.CTkEntry(control_frame, width=80, justify="right")
        self.entry_sample_no.pack(side="left", padx=4)

        ctk.CTkButton(
            control_frame, text="表示", width=80,
            fg_color="#D3D3D3", hover_color="#A9A9A9", text_color="black",
            command=self.show_sample_from_entry
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            control_frame, text="前へ", width=80,
            fg_color="#D3D3D3", hover_color="#A9A9A9", text_color="black",
            command=lambda: self.move_sample_view(-1)
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            control_frame, text="次へ", width=80,
            fg_color="#D3D3D3", hover_color="#A9A9A9", text_color="black",
            command=lambda: self.move_sample_view(1)
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            control_frame, text="このNoを削除", width=120,
            fg_color="#D3D3D3", hover_color="#A9A9A9", text_color="black",
            command=self.delete_current_sample_from_viewer
        ).pack(side="left", padx=12)

        self.lbl_sample_info = ctk.CTkLabel(control_frame, text="")
        self.lbl_sample_info.pack(side="left", padx=10)

        self.sample_fig, self.sample_axes = plt.subplots(1, 2, figsize=(10, 5))
        self.sample_canvas = FigureCanvasTkAgg(self.sample_fig, master=win)
        self.sample_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        self.show_sample_by_index(self.sample_view_index)

    def show_sample_from_entry(self):
        try:
            no = int(self.entry_sample_no.get())
        except ValueError:
            messagebox.showerror("エラー", "サンプルNoは整数で入力してください", parent=self.sample_view_win)
            return

        if not (1 <= no <= len(self.good_map_paths)):
            messagebox.showerror("エラー", f"サンプルNoは1〜{len(self.good_map_paths)}で入力してください", parent=self.sample_view_win)
            return

        self.show_sample_by_index(no - 1)

    def move_sample_view(self, delta):
        if len(self.good_map_paths) == 0:
            return
        new_index = self.sample_view_index + delta
        new_index = max(0, min(new_index, len(self.good_map_paths) - 1))
        self.show_sample_by_index(new_index)

    def show_sample_by_index(self, index):
        if len(self.good_map_paths) == 0:
            return

        index = max(0, min(index, len(self.good_map_paths) - 1))
        self.sample_view_index = index
        sample_no = index + 1

        if hasattr(self, "entry_sample_no"):
            self.entry_sample_no.delete(0, "end")
            self.entry_sample_no.insert(0, str(sample_no))

        original = self.load_original_for_sample(index)
        amap = self.load_map_for_sample(index)

        overlay = self.make_heatmap_overlay(original, amap)

        for ax in self.sample_axes:
            ax.clear()
            ax.axis("off")

        self.sample_axes[0].imshow(original)
        self.sample_axes[0].set_title("Original")

        self.sample_axes[1].imshow(overlay)
        self.sample_axes[1].set_title("Heatmap overlay")

        source = self.source_names[index] if index < len(self.source_names) else ""
        max_score = float(np.max(amap)) if amap is not None else 0.0
        top_value = self.good_top_values[index] if index < len(self.good_top_values) else 0.0
        sampled_count = self.threshold_map_score_samples[index].size if index < len(
            self.threshold_map_score_samples) else 0

        self.lbl_sample_info.configure(
            text=(
                f"No.{sample_no}/{len(self.good_map_paths)}  "
                f"source: {source}  "
                f"max: {max_score:.2f}  "
                f"top平均: {top_value:.2f}  "
                f"sample: {sampled_count}"
            )
        )

        self.sample_canvas.draw()

    def load_original_for_sample(self, index):
        try:
            path = self.original_image_paths[index]
            if Path(path).exists():
                return np.array(Image.open(path).convert("RGB"))
        except Exception:
            pass
        return np.zeros((self.main_app.size[1], self.main_app.size[0], 3), dtype=np.uint8)

    def load_map_for_sample(self, index):
        try:
            path = self.good_map_paths[index]
            if Path(path).exists():
                return np.load(path).astype(np.float32, copy=False)
        except Exception:
            pass
        return np.zeros((self.main_app.size[1], self.main_app.size[0]), dtype=np.float32)

    def make_heatmap_overlay(self, original_rgb, amap):
        if amap is None:
            return original_rgb

        original_rgb = np.asarray(original_rgb, dtype=np.uint8)
        amap = np.asarray(amap, dtype=np.float32)

        if amap.shape[:2] != original_rgb.shape[:2]:
            amap = cv2.resize(amap, (original_rgb.shape[1], original_rgb.shape[0]))

        norm = cv2.normalize(amap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        return cv2.addWeighted(original_rgb, 0.55, heat_rgb, 0.45, 0)

    def delete_current_sample_from_viewer(self):
        if len(self.good_map_paths) == 0:
            return

        sample_no = self.sample_view_index + 1
        ok = messagebox.askyesno(
            "確認",
            f"サンプルNo.{sample_no} を計算用データから削除しますか？\n"
            "削除後は閾値を再計算してください。",
            parent=self.sample_view_win
        )
        if not ok:
            return

        self.delete_sample_by_index(self.sample_view_index)

        if len(self.good_map_paths) == 0:
            try:
                self.sample_view_win.destroy()
            except Exception:
                pass
            return

        new_index = min(self.sample_view_index, len(self.good_map_paths) - 1)
        self.show_sample_by_index(new_index)

    def delete_sample_by_index(self, index):
        if not (0 <= index < len(self.good_map_paths)):
            return False

        for paths in (self.good_map_paths, self.original_image_paths):
            try:
                path = paths[index]
                if Path(path).exists():
                    Path(path).unlink()
            except Exception:
                pass

        del self.good_map_paths[index]
        if index < len(self.original_image_paths):
            del self.original_image_paths[index]
        if index < len(self.source_names):
            del self.source_names[index]
        if index < len(self.threshold_map_score_samples):
            del self.threshold_map_score_samples[index]
        if index < len(self.good_top_values):
            del self.good_top_values[index]

        self.threshold_sample_count = len(self.good_map_paths)
        self.invalidate_threshold_results()
        self.update_count_labels()
        self.update_histogram()
        return True

    # =========================
    # データクリア
    # =========================
    def clear_threshold_data(self):
        self.threshold_map_score_samples = []
        self.good_top_values = []
        self.good_blob_areas = []
        self.original_image_paths = []
        self.source_names = []
        self.threshold_sample_count = 0

        # 一時保存したマップを削除し、新しいフォルダを作る。
        try:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        except Exception:
            pass
        self.temp_dir = Path(tempfile.mkdtemp(prefix="patchcore_threshold_"))
        self.good_map_paths = []

        # サンプリングの再現性を保つため、クリア時に乱数も初期化する。
        self.rng = np.random.default_rng(0)

        self.t_low = None
        self.t_high = None
        self.area_threshold = None

        self.lbl_sample_count.configure(text="画像枚数: 0")
        self.lbl_score_count.configure(text="保持サンプルスコア数: 0")
        self.lbl_top_value_count.configure(text="T_high用代表値数: 0")
        self.lbl_map_path_count.configure(text="保存マップ数: 0")
        self.lbl_blob_area_count.configure(text="面積計算対象ブロブ数: 0")
        self.lbl_threshold_result.configure(text="計算結果: -")

        self.update_histogram()

    def __del__(self):
        # アプリ終了時の掃除。失敗しても動作には影響させない。
        try:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        except Exception:
            pass

    def close(self):
        # 二重close防止
        if getattr(self, "_closing", False):
            return
        self._closing = True

        try:
            # サンプル確認ウィンドウを閉じる
            try:
                if hasattr(self, "sample_view_win") and self.sample_view_win is not None:
                    if self.sample_view_win.winfo_exists():
                        self.sample_view_win.destroy()
            except Exception:
                pass

            self.sample_view_win = None

            # matplotlibを閉じる
            try:
                if hasattr(self, "sample_fig"):
                    plt.close(self.sample_fig)
            except Exception:
                pass

            try:
                if hasattr(self, "fig"):
                    plt.close(self.fig)
            except Exception:
                pass

            # 一時フォルダ削除
            try:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
            except Exception:
                pass

            # 閾値ポップアップを閉じる
            try:
                if hasattr(self, "th_win") and self.th_win is not None:
                    if self.th_win.winfo_exists():
                        self.th_win.destroy()
            except Exception:
                pass

            self.th_win = None

        finally:
            self._closing = False