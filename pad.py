import customtkinter as ctk

class Pad:
    def __init__(self, parent, target):
        # TopLevel
        self.pad = ctk.CTkToplevel(parent)
        self.pad.title("数値入力")
        self.pad.resizable(False, False)

        # 位置：マウス位置付近
        try:
            x = parent.winfo_pointerx()
            y = parent.winfo_pointery()
            self.pad.geometry(f"+{x}+{y}")
        except Exception:
            pass

        self.target = target
        self.value = ""

        # ルートより手前に出す
        try:
            self.pad.transient(parent)
        except Exception:
            pass

        # フレーム
        frame = ctk.CTkFrame(self.pad)
        frame.pack(padx=10, pady=10)

        # 表示Entry
        self.entry_pad = ctk.CTkEntry(
            frame,
            justify="right",
            width=320,
            height=50,
            font=ctk.CTkFont(size=25),
        )
        self.entry_pad.grid(row=0, column=0, columnspan=3, padx=10, pady=(5, 10), sticky="ew")
        self.entry_pad.insert(0, "0")

        # ボタン定義
        buttons = [
            "7", "8", "9",
            "4", "5", "6",
            "1", "2", "3",
            ".", "0", "←",
            "OK",
        ]

        # 数字・記号ボタン
        for i, text in enumerate(buttons[:-1]):
            btn = ctk.CTkButton(
                frame,
                text=text,
                width=90,
                height=60,
                font=ctk.CTkFont(size=25, weight="bold"),
                corner_radius=8,
                fg_color="#3a3a3a",
                hover_color="#505050",
                text_color="white",
                border_width=1,
                border_color="#777777",
                command=lambda t=text: self.on_button(t),
            )
            btn.grid(row=1 + i // 3, column=i % 3, padx=5, pady=5, sticky="nsew")

        # OK
        ok_btn = ctk.CTkButton(
            frame,
            text="OK",
            width=280,
            height=60,
            font=ctk.CTkFont(size=25, weight="bold"),
            corner_radius=10,
            fg_color="#2f6f3e",
            hover_color="#3d8a4f",
            text_color="white",
            command=lambda: self.on_button("OK"),
        )
        ok_btn.grid(row=5, column=0, columnspan=3, pady=(10, 5), sticky="ew")

        # Cancel
        cancel = ctk.CTkButton(
            frame,
            text="Cancel",
            width=280,
            height=60,
            font=ctk.CTkFont(size=25),
            corner_radius=10,
            fg_color="#803030",
            hover_color="#a04040",
            text_color="white",
            command=self.destroy,
        )
        cancel.grid(row=6, column=0, columnspan=3, pady=(10, 5), sticky="ew")

        # グリッド伸縮
        for c in range(3):
            frame.grid_columnconfigure(c, weight=1)

        self.pad.update_idletasks()
        self.pad.after(10, self.pad.grab_set)
        self.pad.focus_force()

        self.pad.protocol("WM_DELETE_WINDOW", self.destroy)

    def on_button(self, char):
        if char == "←":
            self.value = self.value[:-1]

        elif char == ".":
            if "." not in self.value:
                if self.value == "":
                    self.value = "0."
                else:
                    self.value += "."

        elif char == "OK":
            if self.value not in ("", "."):
                self.target.delete(0, "end")
                self.target.insert(0, self.value)
            self.destroy()
            return

        else:
            self.value += char

        self.entry_pad.delete(0, "end")
        self.entry_pad.insert(0, self.value if self.value else "0")

    def destroy(self):
        try:
            self.pad.grab_release()
        except Exception:
            pass
        self.pad.destroy()