"""
interactive_calib_live.py
يلتقط إطار شاشة واحد ثم يطلق معايرة من الصورة الثابتة.
"""
import cv2
from capture import grab_full_screen


def interactive_calibrate_window_once():
    print("Capturing one frame for calibration (preview).")
    preview_img = grab_full_screen()
    if preview_img is None:
        print("ERROR: failed to grab screen.")
        return None, None
    from calibrate_from_image import interactive_calibrate_from_image
    return interactive_calibrate_from_image(preview_img)


if __name__ == "__main__":
    roi, shooter = interactive_calibrate_window_once()
    print("Result:", roi, shooter)
