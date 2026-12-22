import tkinter as tk
import customtkinter as ctk
from collections import defaultdict
import os
from tkinter import filedialog, messagebox, simpledialog
import json


class Chart:
    def __init__(self, parent, callback_on_done, initial_data=None, filename=None, auto=False):

        self.callback_on_done = callback_on_done

        # ---- ボタン見た目を統一（要望のスタイル）----
        self.BTN_STYLE = dict(
            fg_color="#D3D3D3",
            hover_color="#A9A9A9",
            border_color="#9C9C9C",
            border_width=1,
            text_color="black",
            corner_radius=6,
        )

        def mkbtn(master, text, command=None, **kwargs):
            return ctk.CTkButton(
                master, text=text, command=command,
                **self.BTN_STYLE, **kwargs
            )

        self._mkbtn = mkbtn

        self.popup = ctk.CTkToplevel(parent)
        self.popup.title("フローチャート")
        self.popup.geometry("700x700")
        self.popup.lift()

        self.nodes = initial_data or {}
        self.next_node_id = max(self.nodes.keys()) + 1 if self.nodes else 1
        self.filename = filename

        self.popup.grid_rowconfigure(0, weight=1)
        self.popup.grid_columnconfigure(0, weight=1)

        # ✅ tk.Frame → ctk.CTkFrame
        self.flow_frame = ctk.CTkFrame(self.popup)
        self.flow_frame.grid(row=0, column=0, sticky="nsew")

        self.available_actions = [

            "フォルダ作成", "ダイカスト用フォルダ作成",
             
            "AC接続確認", "MLC接続", "CLC接続", "ファイル名決定","画像収集モード",

            "LCキャプチャ", "LC画像保存", "MLC切断", "CLC切断",
            
            "内面検査準備", 
             
            "ダミーノード",

            "PLC接続", "検査準備確認", "PLC検査トリガー待機", "PLC通信終了"
            
        ]

        # ✅ tk.Frame → ctk.CTkFrame
        self.btn_frame = ctk.CTkFrame(self.popup, width=200)
        self.btn_frame.grid(row=0, column=1, sticky="ns", padx=(0, 6), pady=6)

        self.btn_top = ctk.CTkFrame(self.btn_frame)
        self.btn_top.pack(side="top", fill="x", padx=6, pady=(6, 3))

        self.btn_bottom = ctk.CTkFrame(self.btn_frame)
        self.btn_bottom.pack(side="bottom", fill="x", padx=6, pady=(3, 6))

        # ---- ボタンは全部統一スタイル ----
        self._mkbtn(self.btn_top, "読み込み", command=self.read_structure, font=("Arial", 14), width=120).pack(padx=2, pady=2)
        self._mkbtn(self.btn_top, "追加",   command=self.add_node,        font=("Arial", 14), width=120).pack(padx=2, pady=2)
        self._mkbtn(self.btn_top, "挿入",   command=self.insert_node,     font=("Arial", 14), width=120).pack(padx=2, pady=2)
        self._mkbtn(self.btn_top, "削除",   command=self.delete_node,     font=("Arial", 14), width=120).pack(padx=2, pady=2)
        self._mkbtn(self.btn_top, "一括削除", command=self.delete_node_all, font=("Arial", 14), width=120).pack(padx=2, pady=2)

        self._mkbtn(self.btn_bottom, "保存", command=self.save_structure, font=("Arial", 14), width=120).pack(padx=2, pady=2)
        self._mkbtn(self.btn_bottom, "設定", command=self.ready_ok,       font=("Arial", 14), width=120).pack(padx=2, pady=2)

        # ✅ Canvasはctkに無いので tk.Canvas のまま（ここだけ例外）
        self.flow_canvas = tk.Canvas(self.flow_frame, bg="#EBEBEB", highlightthickness=0)
        self.flow_canvas.grid(row=0, column=0, sticky="nsew")

        self.flow_frame.grid_rowconfigure(0, weight=1)
        self.flow_frame.grid_columnconfigure(0, weight=1)

        # スクロールバーはctkでOK（今のままでOK）
        self.scrollbar_y = ctk.CTkScrollbar(self.flow_frame, orientation=tk.VERTICAL, command=self.flow_canvas.yview)
        self.scrollbar_y.grid(row=0, column=1, sticky="ns")

        self.scrollbar_x = ctk.CTkScrollbar(self.flow_frame, orientation=tk.HORIZONTAL, command=self.flow_canvas.xview)
        self.scrollbar_x.grid(row=1, column=0, sticky="ew")

        self.flow_canvas.configure(yscrollcommand=self.scrollbar_y.set, xscrollcommand=self.scrollbar_x.set)

        if self.filename and os.path.exists(self.filename):
            self.load_structure_from_file(self.filename)
            if auto:
                self.popup.after(100, lambda: self.ready_ok(auto=True))
            else:
                self.draw_nodes()
        else:
            self.draw_nodes()

    # --- ここから下はあなたのロジック基本そのまま ---
    # is_within_loop, compute_layout, draw_nodes は変更不要（Canvasがtkなのでそのまま動く）

    def is_within_loop(self, node_id):
        loop_start_ids = [n.id for n in self.nodes.values() if n.is_loop_start]
        loop_end_ids = [n.id for n in self.nodes.values() if n.is_loop_end]
        if not loop_start_ids or not loop_end_ids:
            return False

        visited = set()

        def dfs(nid):
            visited.add(nid)
            if self.nodes[nid].is_loop_end:
                return
            for cid in self.nodes[nid].children:
                if cid not in visited:
                    dfs(cid)

        for sid in loop_start_ids:
            visited.clear()
            dfs(sid)
            for eid in loop_end_ids:
                if eid in visited and node_id in visited:
                    return True
        return False

    def compute_layout(self):
        self.layers = defaultdict(list)

        def dfs(node_id, depth):
            self.layers[depth].append(node_id)
            for child_id in self.nodes[node_id].children:
                dfs(child_id, depth + 1)

        roots = [n.id for n in self.nodes.values() if n.parent_id is None]
        for root_id in roots:
            dfs(root_id, 0)

        for depth, node_ids in self.layers.items():
            for i, nid in enumerate(node_ids):
                node = self.nodes[nid]
                node.x = 200 + i * 200
                node.y = 50 + depth * 110



    def draw_nodes(self):
        def round_rect(canvas, x, y, w, h, r=10, **kw):
            x2, y2 = x+w, y+h
            pts = [
                x+r, y,  x2-r, y,  x2, y,   x2, y+r,
                x2, y2-r, x2, y2,  x2-r, y2, x+r, y2,
                x, y2,   x, y2-r,  x, y+r,  x, y
            ]
            return canvas.create_polygon(pts, smooth=True, **kw)

        def draw_shadowed_round_rect(canvas, x, y, w, h, r=12,
                                    fill="#CAE6FF", outline="#6BA7D6",
                                    shadow_dx=3, shadow_dy=4,
                                    shadow_color="#000000", shadow_stipple="gray25",
                                    width=1):
            # 影（網掛けで半透明風）
            if shadow_dx or shadow_dy:
                try:
                    round_rect(canvas, x+shadow_dx, y+shadow_dy, w, h, r,
                            fill=shadow_color, outline="", stipple=shadow_stipple)
                except tk.TclError:
                    round_rect(canvas, x+shadow_dx, y+shadow_dy, w, h, r,
                            fill="#333333", outline="")
            # 本体
            return round_rect(canvas, x, y, w, h, r, fill=fill, outline=outline, width=width)

        c = self.flow_canvas

        xview = c.xview()  
        yview = c.yview()

        
        c.delete("all")
        self.compute_layout()

        # 見た目の定数
        NODE_W, NODE_H, R = 180, 60, 12
        COLOR_LOOP = {"fill": "#FFD79A", "outline": "#D89B3A"}       # ループ中
        COLOR_NORM = {"fill": "#D6ECFF", "outline": "#6BA7D6"}       # 通常
        TEXT_COLOR = "#222222"
        TITLE_FONT = ("Arial", 10, "bold")
        BODY_FONT  = ("Arial", 10)

        # --- ノード本体 ---
        for node in self.nodes.values():
            x, y = node.x, node.y

            # 色決定
            style = COLOR_LOOP if self.is_within_loop(node.id) else COLOR_NORM

            # 角丸＋シャドウ
            draw_shadowed_round_rect(
                c, x, y, NODE_W, NODE_H, r=R,
                fill=style["fill"], outline=style["outline"], width=1
            )

            # タイトル行（ID）
            c.create_text(x+12, y+16, text=f"ID:{node.id}", anchor="w",
                        fill=TEXT_COLOR, font=TITLE_FONT)

            # 本文（アクション）
            c.create_text(x+12, y+36, text=node.action, anchor="w",
                        fill=TEXT_COLOR, font=BODY_FONT)

            # 角丸ピル型バッジ（ループ開始/終了）
            if node.is_loop_start:
                c.create_oval(x+NODE_W-88, y+10, x+NODE_W-12, y+26,
                            fill="#FFE9B8", outline="#D2AA52")
                c.create_text(x+NODE_W-50, y+18, text="ループ開始",
                            fill="black", font=("Arial", 9))
            if node.is_loop_end:
                c.create_oval(x+NODE_W-88, y+NODE_H-26, x+NODE_W-12, y+NODE_H-10,
                            fill="#E7F9E7", outline="#7DB67D")
                c.create_text(x+NODE_W-50, y+NODE_H-18, text="ループ終了",
                            fill="black", font=("Arial", 9))

        # --- エッジ（曲線＋矢印を少し太く） ---
        for node in self.nodes.values():
            if node.parent_id is not None:
                parent = self.nodes[node.parent_id]
                px, py = parent.x + NODE_W//2, parent.y + NODE_H
                cx, cy = node.x   + NODE_W//2, node.y
                # ベジェ風に“なめらか”
                # c.create_line(px, py,
                #             px, (py+cy)//2,
                #             cx, (py+cy)//2,
                #             cx, cy,
                #             smooth=True, splinesteps=20,
                #             fill="#444444", width=2,
                #             arrow=tk.LAST, arrowshape=(10, 12, 4))

                # 直角エルボー（角丸）で配線する：左右どちらでもOK＋短距離ガード
                # r_base = 12
                color = "#444444"
                w = 2

                my = (py + cy) // 2       # 縦の中間Y
                dx = cx - px              # 親→子のX差
                dy = cy - py              # 親→子のY差（通常は正）

                # 半径は距離に合わせて縮める（はみ出し防止）
                r = 6

                if r < 2:
                    # 角丸を諦め、エルボー（直角）だけにする
                    # 親↓→子（右／左どちらでもOK）
                    c.create_line(px, py, px, my, fill=color, width=w)
                    c.create_line(px, my, cx, my, fill=color, width=w)
                    c.create_line(cx, my, cx, cy, fill=color, width=w)
                    c.create_line(cx, cy-1, cx, cy, fill=color, width=w,
                                arrow=tk.LAST, arrowshape=(10, 12, 4))
                else:
                    if dx == 0:
                        c.create_line(px, py, cx, cy, fill=color, width=w,
                                    arrow=tk.LAST, arrowshape=(10, 12, 4))
                        continue

                    if dx > 0:
                        # print("3")
                        # ---- 右折（下→右→下）----
                        # 縦（親から中間Y-r）
                        c.create_line(px, py, px, my - r, fill=color, width=w)
                        # 角1：下→右（右下象限、反時計まわり）
                        c.create_arc(px , my - 2*r, px + 2*r, my ,
                                    start=180, extent=90, style=tk.ARC,
                                    outline=color, width=w)
                        # 水平（px+r → cx-r）
                        c.create_line(px + r, my, cx - r, my, fill=color, width=w)
                        # 角2：右→下（左下象限、反時計まわり）
                        c.create_arc(cx - 2*r, my , cx , my + 2*r,
                                    start=90, extent=-90, style=tk.ARC,
                                    outline=color, width=w)
                        # 縦（中間Y+r → 子）
                        c.create_line(cx, my + r, cx, cy, fill=color, width=w)
                        # 矢印
                        c.create_line(cx, cy-1, cx, cy, fill=color, width=w,
                                    arrow=tk.LAST, arrowshape=(10, 12, 4))
                    else:
                        # ---- 左折（下→左→下）----
                        # 縦（親から中間Y-r）
                        c.create_line(px, py, px, my - r, fill=color, width=w)
                        # 角1：下→左（左下象限、時計まわり）
                        c.create_arc(px - r, my - r, px + r, my + r,
                                    start=0, extent=-90, style=tk.ARC,
                                    outline=color, width=w)
                        # 水平（px-r → cx+r）※左向き
                        c.create_line(px - r, my, cx + r, my, fill=color, width=w)
                        # 角2：右→下（右下象限、時計まわり：右→下に曲げる）
                        c.create_arc(cx - r, my - r, cx + r, my + r,
                                    start=0, extent=-90, style=tk.ARC,
                                    outline=color, width=w)
                        # 縦（中間Y+r → 子）
                        c.create_line(cx, my + r, cx, cy, fill=color, width=w)
                        # 矢印
                        c.create_line(cx, cy-1, cx, cy, fill=color, width=w,
                                    arrow=tk.LAST, arrowshape=(10, 12, 4))



        c.configure(scrollregion=c.bbox("all"))

        if xview:
            c.xview_moveto(xview[0])
        if yview:
            c.yview_moveto(yview[0])



    def add_node(self):
        self.dialog_add = ctk.CTkToplevel(self.popup)
        self.dialog_add.geometry("300x250")
        self.dialog_add.title("ノード追加")

        ctk.CTkLabel(self.dialog_add, text="追加するアクション").pack(pady=5)

        self.selected_action = tk.StringVar(value=self.available_actions[0])

        self.action_combo = ctk.CTkComboBox(
            self.dialog_add,
            values=self.available_actions,
            variable=self.selected_action,
            state="readonly",
        )
        self.action_combo.pack(pady=5)
        self.action_combo.set(self.available_actions[0])

        ctk.CTkLabel(self.dialog_add, text="親IDを指定").pack(pady=(8, 2))

        # ✅ tk.Entry → ctk.CTkEntry
        self.parent_entry_add = ctk.CTkEntry(self.dialog_add)
        self.parent_entry_add.pack(pady=5)

        loop_start_var = tk.BooleanVar()
        loop_end_var = tk.BooleanVar()

        ctk.CTkCheckBox(self.dialog_add, text="ループ開始", variable=loop_start_var).pack(pady=2)
        ctk.CTkCheckBox(self.dialog_add, text="ループ終了", variable=loop_end_var).pack(pady=2)

        def on_submit():
            action = self.selected_action.get()
            parent_id = None
            if self.nodes:
                try:
                    parent_input = self.parent_entry_add.get()
                    if parent_input:
                        parent_id_val = int(parent_input)
                        if parent_id_val in self.nodes:
                            parent_id = parent_id_val
                        else:
                            raise ValueError
                except:
                    messagebox.showerror("エラー", "無効な親IDです", parent=self.dialog_add)
                    self.dialog_add.destroy()
                    return

            node = Node(self.next_node_id, action, parent_id)
            node.is_loop_start = loop_start_var.get()
            node.is_loop_end = loop_end_var.get()
            self.nodes[self.next_node_id] = node
            if parent_id:
                self.nodes[parent_id].children.append(node.id)
            self.next_node_id += 1
            self.dialog_add.destroy()
            self.draw_nodes()

        # ✅ tk.Button → ctk.CTkButton（統一スタイル）
        self._mkbtn(self.dialog_add, "追加", command=on_submit, width=120).pack(pady=8)

    def delete_node(self):
        try:
            node_id = int(simpledialog.askstring("ノード削除", "削除するノードのIDを入力", parent=self.popup))
            if node_id not in self.nodes:
                messagebox.showerror("エラー", "そのIDのノードは存在しません", parent=self.popup)
                return

            parent_id = self.nodes[node_id].parent_id
            if parent_id and node_id in self.nodes[parent_id].children:
                self.nodes[parent_id].children.remove(node_id)
            for child_id in self.nodes[node_id].children:
                self.nodes[child_id].parent_id = None
            del self.nodes[node_id]
            self.draw_nodes()
        except:
            pass

    def delete_node_all(self):
        self.nodes.clear()
        self.filename = None
        self.next_node_id = 1
        self.draw_nodes()

    def insert_node(self):
        self.dialog_insert = ctk.CTkToplevel(self.popup)
        self.dialog_insert.title("ノード挿入")

        ctk.CTkLabel(self.dialog_insert, text="挿入するアクション").pack(pady=5)

        self.insert_action = tk.StringVar(value=self.available_actions[0])

        self.action_combo = ctk.CTkComboBox(
            self.dialog_insert,
            values=self.available_actions,
            variable=self.insert_action,
            state="readonly",
        )
        self.action_combo.pack(pady=5)
        self.action_combo.set(self.available_actions[0])

        ctk.CTkLabel(self.dialog_insert, text="親IDを指定").pack(pady=(8, 2))
        self.parent_entry_insert = ctk.CTkEntry(self.dialog_insert)
        self.parent_entry_insert.pack(pady=5)

        ctk.CTkLabel(self.dialog_insert, text="子IDを指定").pack(pady=(8, 2))
        self.child_entry_insert = ctk.CTkEntry(self.dialog_insert)
        self.child_entry_insert.pack(pady=5)

        def insert():
            try:
                action = self.insert_action.get()
                parent_id = int(self.parent_entry_insert.get())
                child_id = int(self.child_entry_insert.get())

                if parent_id not in self.nodes or child_id not in self.nodes:
                    messagebox.showerror("エラー", "無効なノードID", parent=self.dialog_insert)
                    return

                if not action:
                    return

                new_node = Node(self.next_node_id, action, parent_id)
                self.nodes[self.next_node_id] = new_node
                self.nodes[parent_id].children.remove(child_id)
                self.nodes[parent_id].children.append(self.next_node_id)
                self.nodes[child_id].parent_id = self.next_node_id
                new_node.children.append(child_id)
                self.next_node_id += 1
                self.draw_nodes()

            except:
                messagebox.showerror("エラー", "入力エラーが発生しました", parent=self.dialog_insert)

        self._mkbtn(self.dialog_insert, "挿入", command=insert, width=120).pack(pady=8)

    def save_structure(self):
        structure = [
            {
                "id": node.id,
                "action": node.action,
                "parent_id": node.parent_id,
                "is_loop_start": node.is_loop_start,
                "is_loop_end": node.is_loop_end
            } for node in self.nodes.values()
        ]
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json")],
            title="保存先とファイル名を選択",
            parent=self.popup
        )
        if not file_path:
            return

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(structure, f, ensure_ascii=False, indent=2)

        self.filename = file_path

    def read_structure(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("JSON Files", "*.json")],
            title="読み込むJSONファイルを選択",
            parent=self.popup
        )
        if not file_path:
            return

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.nodes.clear()
        for entry in data:
            node = Node(entry["id"], entry["action"], entry["parent_id"])
            node.is_loop_start = entry.get("is_loop_start", False)
            node.is_loop_end = entry.get("is_loop_end", False)
            self.nodes[node.id] = node

        for node in self.nodes.values():
            if node.parent_id is not None:
                self.nodes[node.parent_id].children.append(node.id)

        self.next_node_id = max(self.nodes.keys()) + 1
        self.filename = file_path
        self.draw_nodes()

    def ready_ok(self, auto=False):
        if auto or messagebox.askyesno("確認", "フローに設定しますか？", parent=self.popup):
            self.popup.destroy()
            self.callback_on_done(self.nodes, self.filename)

    def load_structure_from_file(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.nodes.clear()
        for entry in data:
            node = Node(entry["id"], entry["action"], entry["parent_id"])
            node.is_loop_start = entry.get("is_loop_start", False)
            node.is_loop_end = entry.get("is_loop_end", False)
            self.nodes[node.id] = node

        for node in self.nodes.values():
            if node.parent_id is not None:
                self.nodes[node.parent_id].children.append(node.id)

        self.next_node_id = max(self.nodes.keys()) + 1
        self.filename = file_path
        self.draw_nodes()


    

class Node:
        def __init__(self,id,action,parent_id=None):
            self.id = id
            self.action = action
            self.parent_id = parent_id
            self.children =[]
            self.x = 0
            self.y = 0
            self.is_loop_start = False
            self.is_loop_end = False
