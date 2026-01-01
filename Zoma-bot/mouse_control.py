"""
mouse_control.py (safe / DRY RUN by default)

- DO_ACTUAL_CLICKS = False افتراضياً (لن يقوم بالنقر الحقيقي).
- لتفعيل النقر الحقيقي اتبع:
    from mouse_control import enable_real_clicks
    enable_real_clicks()   # ستطلب تأكيد ثم عدّ تنازلي 5 ثواني قبل السماح بالنقرات الحقيقية
- pyautogui.FAILSAFE=True مفعل: حرّك الماوس إلى زاوية الشاشة (0,0) لوقف البرنامج فوراً.
"""
import pyautogui
import math
from typing import Tuple
import time

# Safety default: don't actually click
DO_ACTUAL_CLICKS = False

# pyautogui safety (move mouse to a corner to abort)
pyautogui.FAILSAFE = True


def enable_real_clicks(confirm: bool = True) -> None:
    """
    Call this to enable real mouse clicks. By default asks for confirmation and gives a 5s countdown
    so you can abort (move mouse to corner) if needed.
    """
    global DO_ACTUAL_CLICKS
    if DO_ACTUAL_CLICKS:
        print("Real clicks are already enabled.")
        return
    if confirm:
        ans = input(
            "Enable real mouse clicks? This will allow the bot to move/click your mouse. Type 'YES' to confirm: ")
        if ans.strip() != "YES":
            print("Confirmation not provided. Aborting enabling real clicks.")
            return
    # countdown
    print("Real clicks will be enabled in 5 seconds. Move mouse to a screen corner to abort (pyautogui.FAILSAFE).")
    for i in range(5, 0, -1):
        print(f"Enabling in {i}...", end="\r")
        time.sleep(1)
    DO_ACTUAL_CLICKS = True
    print("\nReal clicks enabled. Be careful. You can always move mouse to a corner to abort.")


def click_at_point(screen_point: Tuple[int, int], clicks: int = 1, interval: float = 0.02):
    x, y = int(screen_point[0]), int(screen_point[1])
    if DO_ACTUAL_CLICKS:
        try:
            pyautogui.click(x=x, y=y, clicks=clicks, interval=interval)
        except pyautogui.FailSafeException:
            print("pyautogui FAILSAFE triggered — aborting click.")
    else:
        print("DRY RUN: click_at_point", (x, y))


def move_and_click(screen_point: Tuple[int, int]):
    x, y = int(screen_point[0]), int(screen_point[1])
    if DO_ACTUAL_CLICKS:
        try:
            pyautogui.moveTo(x, y, duration=0.05)
            pyautogui.click()
        except pyautogui.FailSafeException:
            print("pyautogui FAILSAFE triggered — aborting move_and_click.")
    else:
        print("DRY RUN: move_and_click to", (x, y))


def angle_to_screen_point(shooter_center: Tuple[int, int], angle_deg: float, distance: int = 300) -> Tuple[int, int]:
    rad = math.radians(angle_deg)
    x = int(shooter_center[0] + distance * math.cos(rad))
    y = int(shooter_center[1] + distance * math.sin(rad))
    return (x, y)
