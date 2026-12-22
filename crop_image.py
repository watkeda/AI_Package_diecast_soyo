from pathlib import Path
import cv2

# 入力フォルダ A
input_dir = Path("/home/soyo/Documents/AIP/diecast_soyo/Images/test/CLC/origin")

# 出力フォルダ B
output_dir = Path("/home/soyo/Documents/AIP/diecast_soyo/Images/test/CLC/cropped")
output_dir.mkdir(parents=True, exist_ok=True)

# クロップ範囲
# x, y は左上座標
# w, h は幅と高さ
x = 0
y = 350
w = 1150
h = 125

# 対象画像拡張子
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

for img_path in input_dir.iterdir():
    if img_path.suffix.lower() not in image_exts:
        continue

    img = cv2.imread(str(img_path))

    if img is None:
        print(f"読み込み失敗: {img_path}")
        continue

    # 画像サイズ確認
    img_h, img_w = img.shape[:2]

    # 範囲外にはみ出さないように補正
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)

    if x1 >= x2 or y1 >= y2:
        print(f"クロップ範囲が不正: {img_path.name}")
        continue

    cropped = img[y1:y2, x1:x2]

    save_path = output_dir / img_path.name
    cv2.imwrite(str(save_path), cropped)

    print(f"保存: {save_path}")