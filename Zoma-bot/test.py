import msszxs.:
import mss.tools
import numpy as np
import cv2

with mss.mss() as sct:
    print("monitors:", sct.monitors)   # طبع معلومات الشاشات
    mon = sct.monitors[0]
    img = sct.grab(mon)
    arr = np.array(img)[:, :, :3]  # RGB
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite("screenshot_test.png", bgr)
    print("saved screenshot_test.png")
