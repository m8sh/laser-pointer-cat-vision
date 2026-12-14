import argparse
import csv
import json
import math
import pathlib
import cv2
import numpy as np

START_TIME = 0.0
END_TIME = None
WORK_WIDTH = 1920
TOPHAT_SIZE = 21
THRESHOLD = 40
MIN_AREA = 2
MAX_AREA = 400
MIN_BRIGHTNESS = 200
STATIC_SAMPLES = 40
STATIC_LEVEL = 0.5
MAX_JUMP = 400
MIN_SCORE = 90
REACQUIRE_SCORE = 120
LOST_AFTER = 15
FLOOR_POLYGON = []
DEBUG_IMAGES = 20
N_LABEL = 80
DISPLAY_WIDTH = 1600
SNAP_RADIUS = 30
MATCH_DIST = 20
OUT = pathlib.Path("data/dots")
RESULTS = pathlib.Path("results")

def open_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError()
    return cap

def video_fps_and_nframes(video_path):
    cap = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, nframes

def get_frames(path, wanted):
    targets = iter(sorted(set(wanted)))
    target = next(targets, None)
    cap = open_video(path)
    idx = 0
    while target is not None and cap.grab() is True:
        if idx == target:
            ok, frame = cap.retrieve()
            if ok:
                yield idx, frame
            target = next(targets, None)
        idx += 1
    cap.release()