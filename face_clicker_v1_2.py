#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 11 21:10:36 2025

@author: guotiankai
"""

# V1_1: Added logging function
# V1_2: Added function pick_second_largest_face

import time
import argparse
from dataclasses import dataclass
import numpy as np
import cv2
import mss
import pyautogui
import logging
from datetime import datetime

pyautogui.FAILSAFE = True  # 鼠标移到左上角会抛异常以“急停”

@dataclass
class Config:
    monitor_index: int = 1        # 1=主屏；多屏可改 2、3...
    min_face: int = 80            # 最小人脸边长（像素），可根据屏幕分辨率调
    click_interval: float = 1.0   # 两次点击之间的最小间隔（秒），防止连点
    move_smooth: float = 0.25     # 鼠标平滑系数(0~1)，越大越平滑
    draw_preview: bool = True     # 是否显示预览窗口
    confidence: float = 1.3       # Haar 的 scaleFactor（越小越敏感，1.1~1.4）
    neighbors: int = 7            # Haar 的 minNeighbors（越大越严格，5~8）

class HaarFaceDetector:
    def __init__(self, cfg: Config):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.model = cv2.CascadeClassifier(cascade_path)
        if self.model.empty():
            raise RuntimeError("无法加载 Haar 人脸分类器。请确认 OpenCV 已正确安装。")
        self.cfg = cfg

    def detect(self, gray):
        faces = self.model.detectMultiScale(
            gray,
            scaleFactor=self.cfg.confidence,
            minNeighbors=self.cfg.neighbors,
            minSize=(self.cfg.min_face, self.cfg.min_face)
        )
        return faces

def pick_largest_face(faces):
    if len(faces) == 0:
        return None
    # faces: (x, y, w, h)
    areas = [w * h for (_, _, w, h) in faces]
    idx = int(np.argmax(areas))
    return faces[idx]

def pick_second_largest_face(faces):
    """返回第二大的人脸（如果只有1张，则返回该人脸；没有则None）"""
    if len(faces) == 0:
        return None
    if len(faces) == 1:
        return faces[0]
    # faces: (x, y, w, h)
    areas = [w * h for (_, _, w, h) in faces]
    sorted_idx = np.argsort(areas)[::-1]  # 从大到小排序
    return faces[sorted_idx[1]]  # 第二大

def ema_point(prev, target, alpha):
    """指数平滑，让鼠标移动更柔和"""
    if prev is None:
        return target
    return (int(prev[0] + alpha * (target[0] - prev[0])),
            int(prev[1] + alpha * (target[1] - prev[1])))

def main():
    # 日志配置
    log_filename = f"face_clicker_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info("程序启动，日志记录开始。")
    
    
    parser = argparse.ArgumentParser(description="Real-time face detect on screen, move & click mouse.")
    parser.add_argument("--monitor", type=int, default=1, help="监视器序号（mss 从 1 开始，1=主屏）")
    parser.add_argument("--min-face", type=int, default=80, help="最小人脸尺寸（像素）")
    parser.add_argument("--interval", type=float, default=1.0, help="两次点击最小间隔（秒）")
    parser.add_argument("--no-preview", action="store_true", help="不显示预览窗口")
    parser.add_argument("--scale", type=float, default=1.3, help="Haar scaleFactor (1.1~1.4)")
    parser.add_argument("--neighbors", type=int, default=7, help="Haar minNeighbors (5~8)")
    args = parser.parse_args()

    cfg = Config(
        monitor_index=args.monitor,
        min_face=args.min_face,
        click_interval=args.interval,
        draw_preview=not args.no_preview,
        confidence=args.scale,
        neighbors=args.neighbors
    )

    detector = HaarFaceDetector(cfg)

    last_click_time = 0.0
    smooth_cursor = None

    with mss.mss() as sct:
        monitors = sct.monitors
        if cfg.monitor_index < 1 or cfg.monitor_index >= len(monitors):
            raise ValueError(f"监视器序号无效。共有 {len(monitors)-1} 个显示器（1..{len(monitors)-1}）。")
        mon = monitors[cfg.monitor_index]

        # 预览窗口名
        win_name = "Face Clicker Preview (press Q to quit)"
        if cfg.draw_preview:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 800, 450)

        while True:
            # 抓取屏幕
            '''
            raw = sct.grab(mon)  # BGRA
            frame = np.array(raw)[:, :, :3]  # BGR
            '''
            raw = sct.grab(mon)  # BGRA
            frame = np.array(raw, dtype=np.uint8)  # 保证类型
            frame = frame[:, :, :3]  # 去掉 alpha 通道，保留 BGR
            frame = np.ascontiguousarray(frame)    # 保证内存连续
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            

            # 检测人脸
            faces = detector.detect(gray)
            largest = pick_largest_face(faces)
            '''
            target_face = pick_second_largest_face(faces)
            largest = target_face
            ''' 
            target_center = None
            if largest is not None:
                x, y, w, h = largest
                cx = mon["left"] + x + w // 2
                cy = mon["top"] + y + h // 2
                target_center = (cx, cy)

                # 预览框
                if cfg.draw_preview:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.circle(frame, (x + w // 2, y + h // 2), 5, (0, 255, 0), -1)

            # 鼠标移动 + 点击
            now = time.time()
            if target_center is not None:
                # 平滑移动
                smooth_cursor = ema_point(smooth_cursor, target_center, cfg.move_smooth)
                try:
                    pyautogui.moveTo(smooth_cursor[0], smooth_cursor[1], duration=0)
                except pyautogui.FailSafeException:
                    print("Fail-safe 触发（鼠标到左上角）。退出。")
                    break

                # 点击节流：只要检测到脸且距离上次点击超过间隔，就点一次
                if (now - last_click_time) >= cfg.click_interval:
                    try:
                        pyautogui.click(button="left")
                        last_click_time = now
                        # 记录日志
                        logging.info(f"点击位置: {smooth_cursor}, 人脸框: (x={x}, y={y}, w={w}, h={h})")
                    except pyautogui.FailSafeException:
                        print("Fail-safe 触发（鼠标到左上角）。退出。")
                        logging.info("程序结束。")
                        break
            else:
                # 没有脸时，不移动不点击；慢慢放弃平滑目标
                smooth_cursor = None

            # 预览 & 退出
            if cfg.draw_preview:
                # 预览里使用相对坐标画十字光标
                if target_center is not None:
                    # 映射到 frame 相对坐标
                    rx = target_center[0] - mon["left"]
                    ry = target_center[1] - mon["top"]
                    cv2.drawMarker(frame, (rx, ry), (0, 255, 255),
                                   markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)
                cv2.imshow(win_name, frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                    break
            else:
                # 无预览模式下，稍作休眠避免占满 CPU
                time.sleep(0.01)
    logging.info("程序结束。")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()