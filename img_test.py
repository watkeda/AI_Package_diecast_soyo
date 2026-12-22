import cv2


img = cv2.imread("/home/soyo/Documents/AIP/diecast_soyo/test/img_notkey_0001.png")
print(img.ndim, img.shape[2])
cv2.imshow("k",img)


if img is None:
    print("画像を読み込めませんでした:")
else:
    cv2.imshow("k", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()