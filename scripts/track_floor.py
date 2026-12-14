import argparse
import csv
import json
import math
import pathlib
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from build_dataset import CAT, DOG, KEYPOINTS, square_crop
from calibrate_floor import FLOOR_POINTS, MARK_NAMES, image_to_floor, load_homography
from detect_dot import get_frames, video_fps_and_nframes

# Settings
DETECTOR = "yolo11n.pt"
POSE_MODEL = "models/best.pt"
CONFIDENCE = 0.15
DETECT_IMGSIZE = 640
POSE_IMGSIZE = 384
KEYPOINT_CONF = 0.5
FRAME_STRIDE = 3
START_TIME = 0.0
END_TIME = None
CLOSE_DISTANCE = 0.5 # metres; how near the dot counts as "close" in the summary

CALIBRATION = pathlib.Path("data/calibration")
DOTS = pathlib.Path("data/dots")
OUT = pathlib.Path("data/tracks")
RESULTS = pathlib.Path("results")


def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_path", type=pathlib.Path)
    return parser.parse_args()


def read_dots(session):
    dots_path = DOTS / f"{session}_dots.csv"
    if not dots_path.exists():
        print(f"No {dots_path}")
        return {}
    dots = {}
    with dots_path.open() as dots_file:
        for row in csv.DictReader(dots_file):
            if row["found"] == "1":
                dots[int(row["frame"])] = (float(row["x"]), float(row["y"]))
    return dots


def find_cat(detector, pose_model, frame):
    height, width = frame.shape[:2]
    result = detector.predict(frame, classes=[CAT, DOG], conf=CONFIDENCE, imgsz=DETECT_IMGSIZE, verbose=False)[0]
    box_confs = result.boxes.conf.tolist()
    if not box_confs:
        return None
    best = box_confs.index(max(box_confs))
    box = tuple(result.boxes.xyxy.tolist()[best])
    cat = {"box": box, "conf": box_confs[best], "points": None}

    x0, y0, side = square_crop(box, width, height)
    crop = frame[y0:y0 + side, x0:x0 + side]
    pose = pose_model.predict(crop, imgsz=POSE_IMGSIZE, verbose=False)[0]
    pose_confs = pose.boxes.conf.tolist()
    if not pose_confs:
        return cat
    pose_best = pose_confs.index(max(pose_confs))
    crop_points = pose.keypoints.xy.tolist()[pose_best]
    point_confs = [1.0] * len(KEYPOINTS)
    if pose.keypoints.conf is not None:
        point_confs = pose.keypoints.conf.tolist()[pose_best]

    points = []
    for i in range(len(KEYPOINTS)):
        crop_x, crop_y = crop_points[i]
        points.append((x0 + crop_x, y0 + crop_y, point_confs[i]))
    cat["points"] = points
    return cat


def cat_floor_pixel(cat):
    seen = []
    if cat["points"] is not None:
        for name in ["right_front_paw", "left_front_paw"]:
            paw = cat["points"][KEYPOINTS.index(name)]
            if paw[2] >= KEYPOINT_CONF:
                seen.append(paw)
    if len(seen) == 2:
        return ((seen[0][0] + seen[1][0]) / 2, (seen[0][1] + seen[1][1]) / 2), "paws"
    if len(seen) == 1:
        return (seen[0][0], seen[0][1]), "paw"
    x1, y1, x2, y2 = cat["box"]
    return ((x1 + x2) / 2, y2), "box"


def to_floor(pixel, homography, scale_x, scale_y):
    floor_point = image_to_floor([(pixel[0] * scale_x, pixel[1] * scale_y)], homography)[0]
    return float(floor_point[0]), float(floor_point[1])


def field_names():
    names = ["frame", "time_s", "cat_found", "cat_conf", "box_x1", "box_y1", "box_x2", "box_y2"]
    for keypoint in KEYPOINTS:
        names += [f"{keypoint}_x", f"{keypoint}_y", f"{keypoint}_conf"]
    names += ["cat_floor_x", "cat_floor_y", "cat_from", "dot_found", "dot_x", "dot_y", "dot_floor_x", "dot_floor_y",
              "cat_dot_distance_m"]
    return names


def draw_map(rows, session, map_path):
    cat_xs = []
    cat_ys = []
    dot_xs = []
    dot_ys = []
    for row in rows:
        if row["cat_floor_x"] != "":
            cat_xs.append(row["cat_floor_x"])
            cat_ys.append(row["cat_floor_y"])
        if row["dot_floor_x"] != "":
            dot_xs.append(row["dot_floor_x"])
            dot_ys.append(row["dot_floor_y"])

    mark_xs = []
    mark_ys = []
    for name in MARK_NAMES:
        mark_xs.append(FLOOR_POINTS[name][0])
        mark_ys.append(FLOOR_POINTS[name][1])

    all_xs = mark_xs + cat_xs + dot_xs
    all_ys = mark_ys + cat_ys + dot_ys
    left = min(np.percentile(all_xs, 1), min(mark_xs)) - 0.5
    right = max(np.percentile(all_xs, 99), max(mark_xs)) + 0.5
    bottom = min(np.percentile(all_ys, 1), min(mark_ys)) - 0.5
    top = max(np.percentile(all_ys, 99), max(mark_ys)) + 0.5

    figure, axes = plt.subplots(figsize=(7, 7))
    axes.scatter(cat_xs, cat_ys, s=6, alpha=0.35, color="tab:blue", label="cat (front paws)")
    axes.scatter(dot_xs, dot_ys, s=6, alpha=0.35, color="tab:red", label="laser dot")
    axes.scatter(mark_xs, mark_ys, s=60, marker="x", color="black", label="tape marks")
    for name in MARK_NAMES:
        axes.annotate(name, FLOOR_POINTS[name], textcoords="offset points", xytext=(6, 6))
    axes.set_xlim(left, right)
    axes.set_ylim(bottom, top)
    axes.set_aspect("equal")
    axes.grid(True, alpha=0.3)
    axes.set_xlabel("metres along A to B")
    axes.set_ylabel("metres away from A–B")
    axes.set_title(f"{session}: where the cat and the dot went, seen from above")
    axes.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(map_path, dpi=150)
    plt.close(figure)


def main():
    args = arg_parse()
    video_path = args.video_path
    if not video_path.exists():
        raise FileNotFoundError(f"No {video_path}")
    session = video_path.stem

    calibration_path = CALIBRATION / f"{session}_floor.json"
    if not calibration_path.exists():
        raise FileNotFoundError(f"No {calibration_path}")
    homography = load_homography(calibration_path)
    with open(calibration_path) as calibration_file:
        calibration_width, calibration_height = json.load(calibration_file)["image_size"]

    dots = read_dots(session)

    fps, nframes = video_fps_and_nframes(video_path)
    start_idx = round(START_TIME * fps)
    end_idx = nframes
    if END_TIME is not None:
        end_idx = min(nframes, round(END_TIME * fps))
    wanted = range(start_idx, end_idx, FRAME_STRIDE)

    detector = YOLO(DETECTOR)
    pose_model = YOLO(POSE_MODEL)

    rows = []
    scale_x = None
    scale_y = None
    for idx, frame in get_frames(video_path, wanted):
        if scale_x is None:
            scale_x = calibration_width / frame.shape[1]
            scale_y = calibration_height / frame.shape[0]
            if scale_x != 1 or scale_y != 1:
                print(f"The calibration still is {calibration_width}x{calibration_height} but the video is "
                      f"{frame.shape[1]}x{frame.shape[0]}")

        row = {}
        for name in field_names():
            row[name] = ""
        row["frame"] = idx
        row["time_s"] = round(idx / fps, 3)
        row["cat_found"] = 0
        row["dot_found"] = 0

        cat = find_cat(detector, pose_model, frame)
        if cat is not None:
            row["cat_found"] = 1
            row["cat_conf"] = round(cat["conf"], 3)
            row["box_x1"], row["box_y1"], row["box_x2"], row["box_y2"] = [round(value, 1) for value in cat["box"]]
            if cat["points"] is not None:
                for i, keypoint in enumerate(KEYPOINTS):
                    point_x, point_y, point_conf = cat["points"][i]
                    row[f"{keypoint}_x"] = round(point_x, 1)
                    row[f"{keypoint}_y"] = round(point_y, 1)
                    row[f"{keypoint}_conf"] = round(point_conf, 3)
            pixel, source = cat_floor_pixel(cat)
            floor_x, floor_y = to_floor(pixel, homography, scale_x, scale_y)
            row["cat_floor_x"] = round(floor_x, 3)
            row["cat_floor_y"] = round(floor_y, 3)
            row["cat_from"] = source

        if idx in dots:
            dot_x, dot_y = dots[idx]
            row["dot_found"] = 1
            row["dot_x"] = dot_x
            row["dot_y"] = dot_y
            floor_x, floor_y = to_floor((dot_x, dot_y), homography, scale_x, scale_y)
            row["dot_floor_x"] = round(floor_x, 3)
            row["dot_floor_y"] = round(floor_y, 3)

        if row["cat_floor_x"] != "" and row["dot_floor_x"] != "":
            distance = math.dist((row["cat_floor_x"], row["cat_floor_y"]), (row["dot_floor_x"],
                                                                            row["dot_floor_y"]))
            row["cat_dot_distance_m"] = round(distance, 3)

        rows.append(row)
        if len(rows) % round(10 * fps / FRAME_STRIDE) == 0:
            print(f"{session}: {idx / fps:.0f}")

    OUT.mkdir(parents=True, exist_ok=True)
    track_path = OUT / f"{session}_track.csv"
    with track_path.open("w", newline="") as track_file:
        writer = csv.DictWriter(track_file, fieldnames=field_names())
        writer.writeheader()
        writer.writerows(rows)

    cat_found = 0
    dot_found = 0
    distances = []
    sources = {"paws": 0, "paw": 0, "box": 0}
    for row in rows:
        if row["cat_found"] == 1:
            cat_found += 1
            sources[row["cat_from"]] += 1
        if row["dot_found"] == 1:
            dot_found += 1
        if row["cat_dot_distance_m"] != "":
            distances.append(row["cat_dot_distance_m"])

    median_distance = None
    close_share = None
    if distances:
        median_distance = float(np.median(distances))
        close_count = 0
        for distance in distances:
            if distance <= CLOSE_DISTANCE:
                close_count += 1
        close_share = close_count / len(distances)

    summary = {
        "session": session,
        "frames_checked": len(rows),
        "frame_stride": FRAME_STRIDE,
        "cat_found": cat_found,
        "dot_found": dot_found,
        "both_found": len(distances),
        "cat_position_from": sources,
        "median_cat_dot_distance_m": median_distance,
        "close_distance_m": CLOSE_DISTANCE,
        "share_of_time_close_to_dot": close_share,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / f"track_summary_{session}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    map_path = RESULTS / f"floor_map_{session}.png"
    draw_map(rows, session, map_path)

    print(f"checked {len(rows)} frames: cat in {cat_found}, dot in {dot_found}, both in {len(distances)}")
    print(f"cat position came from both paws {sources['paws']}, one paw {sources['paw']}, box bottom {sources['box']}")
    if median_distance is not None:
        print(f"median cat-to-dot distance {median_distance:.2f} m, within {CLOSE_DISTANCE} m {close_share:.0%} of the "
              f"time")
    print(f"Saved {track_path}, {map_path} and {summary_path}")


if __name__ == "__main__":
    main()