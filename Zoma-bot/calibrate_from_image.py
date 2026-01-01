"""
calibrate_from_image.py
معايرة (ROI و shooter) من صورة ثابتة (تسمح بالتحديد بالسحب والنقر).
"""
import cv2
import argparse
import json
import os


def interactive_calibrate_from_image(img):
    roi = None
    shooter = None
    temp = img.copy()
    preview = img.copy()
    ix = iy = 0
    drawing = False

    def on_mouse(event, x, y, flags, param):
        nonlocal roi, ix, iy, drawing, temp
        if event == cv2.EVENT_LBUTTONDOWN:
            ix, iy = x, y
            drawing = True
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            temp = preview.copy()
            cv2.rectangle(temp, (ix, iy), (x, y), (0, 255, 0), 2)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            x2, y2 = x, y
            left = min(ix, x2)
            top = min(iy, y2)
            width = abs(ix - x2)
            height = abs(iy - y2)
            roi = {"left": left, "top": top, "width": width, "height": height}
            temp = preview.copy()
            cv2.rectangle(temp, (left, top),
                          (left+width, top+height), (0, 255, 0), 2)

    cv2.namedWindow("calib_image", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calib_image", on_mouse)

    print("Instructions: اسحب لتحديد ROI. اضغط 'p' لتحديد مركز الضفدع (انقر داخل النافذة). 's' لحفظ، 'q' للخروج بدون حفظ.")
    while True:
        display = temp.copy()
        if shooter:
            cv2.circle(display, shooter, 6, (0, 255, 255), 2)
        cv2.imshow("calib_image", display)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('p'):
            print("انقر مرة واحدة داخل النافذة لتعيين مركز الضفدع...")
            pts = []

            def pick_point(ev, x, y, fl, par):
                if ev == cv2.EVENT_LBUTTONDOWN:
                    pts.append((x, y))
            cv2.setMouseCallback("calib_image", pick_point)
            while True:
                cv2.imshow("calib_image", temp)
                if cv2.waitKey(1) != -1:
                    break
            if pts:
                shooter = pts[-1]
                print("Shooter set to:", shooter)
            cv2.setMouseCallback("calib_image", on_mouse)
        elif k == ord('s'):
            if roi is None:
                print(
                    "ROI لم يُحدد بعد — رجاءً اسحب مستطيلاً لتحديد منطقة اللعبة أولاً.")
                continue
            if shooter is None:
                cx = roi["left"] + roi["width"] // 2
                cy = roi["top"] + roi["height"] // 2
                ans = input(
                    f"لم يتم تحديد مركز الضفدع. استخدم مركز ROI كمركز ضفدع؟ ({(cx, cy)}) y/n: ").strip().lower()
                if ans == "y":
                    shooter = (cx, cy)
                else:
                    print("لم يتم الحفظ — عين مركز الضفدع ثم اضغط 's' مرة أخرى.")
                    continue
            out = {"roi": roi, "shooter": shooter}
            with open("calib_result.json", "w") as f:
                json.dump(out, f, indent=2)
            print("Saved calib_result.json:", out)
            break
        elif k == ord('q'):
            print("Exiting without saving.")
            break

    cv2.destroyAllWindows()
    return roi, shooter


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python calibrate_from_image.py <image>")
    else:
        img = cv2.imread(sys.argv[1])
        interactive_calibrate_from_image(img)
