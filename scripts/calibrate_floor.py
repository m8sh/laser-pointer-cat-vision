import argparse
import json
import pathlib

import cv2
import numpy as np

MARK_NAMES = ["A", "B", "C", "D", "E"]
FLOOR_POINTS = {
    "A": (0.00, 0.00),
    "B": (2.36, 0.00),
    "C": (2.90, 2.75),
    "D": (1.94, 3.34),
    "E": (1.80, 1.10),
}
DISPLAY_WIDTH = 1600
ZOOM_RADIUS = 60
ZOOM_SIZE = 720
GRID_X = (-1.0, 4.0)
GRID_Y = (-1.0, 5.0)
GRID_STEP = 0.5
RESULTS = pathlib.Path("results")
WINDOW = "calibrate floor"


def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=pathlib.Path)
    return parser.parse_args()


def put_label(view, text, position, size):
    cv2.putText(view, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(view, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2, cv2.LINE_AA)


def click_marks(image):
    height, width = image.shape[:2]
    scale = DISPLAY_WIDTH / width
    overview = cv2.resize(image, (DISPLAY_WIDTH, int(height * scale)), interpolation=cv2.INTER_AREA)
    zoom_scale = ZOOM_SIZE / (2 * ZOOM_RADIUS)

    clicks = []

    def on_mouse(event, mouse_x, mouse_y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((mouse_x, mouse_y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    marks = {}
    zoom_centre = None
    left = 0
    top = 0
    while len(marks) < len(MARK_NAMES):
        name = MARK_NAMES[len(marks)]

        if zoom_centre is None:
            view = overview.copy()
            for done_name in marks:
                mark_x, mark_y = marks[done_name]
                centre = (int(mark_x * scale), int(mark_y * scale))
                cv2.circle(view, centre, 6, (0, 255, 0), 2)
                put_label(view, done_name, (centre[0] + 8, centre[1] - 8), 0.7)
            put_label(view, f"Click mark {name}", (20, 40), 0.9)
        else:
            centre_x, centre_y = zoom_centre
            left = max(0, centre_x - ZOOM_RADIUS)
            top = max(0, centre_y - ZOOM_RADIUS)
            right = min(width, centre_x + ZOOM_RADIUS)
            bottom = min(height, centre_y + ZOOM_RADIUS)
            crop = image[top:bottom, left:right]
            view = cv2.resize(crop, None, fx=zoom_scale, fy=zoom_scale, interpolation=cv2.INTER_NEAREST)
            put_label(view, f"Click the centre of mark {name}", (15, 30), 0.7)

        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("q"):
            cv2.destroyAllWindows()
            return None
        if key == 27:
            zoom_centre = None
            clicks.clear()
        if key == ord("u"):
            if zoom_centre is None:
                if len(marks) > 0:
                    del marks[MARK_NAMES[len(marks) - 1]]

        if len(clicks) > 0:
            mouse_x, mouse_y = clicks.pop(0)
            if zoom_centre is None:
                zoom_centre = (int(mouse_x / scale), int(mouse_y / scale))
            else:
                marks[name] = (left + mouse_x / zoom_scale, top + mouse_y / zoom_scale)
                zoom_centre = None

    cv2.destroyAllWindows()
    return marks


def image_to_floor(points, homography):
    point_array = np.array(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(point_array, homography).reshape(-1, 2)


def fit_homography(image_points):
    source = []
    target = []
    for name in MARK_NAMES:
        source.append(image_points[name])
        target.append(FLOOR_POINTS[name])
    homography, _ = cv2.findHomography(np.array(source, dtype=np.float64), np.array(target, dtype=np.float64), 0)
    return homography


def leave_one_out(image_points):
    errors_cm = {}
    for held_out in MARK_NAMES:
        source = []
        target = []
        for name in MARK_NAMES:
            if name != held_out:
                source.append(image_points[name])
                target.append(FLOOR_POINTS[name])
        homography = cv2.getPerspectiveTransform(np.array(source, dtype=np.float32), np.array(target, dtype=np.float32))
        predicted = image_to_floor([image_points[held_out]], homography)[0]
        error = np.linalg.norm(predicted - np.array(FLOOR_POINTS[held_out]))
        errors_cm[held_out] = float(error * 100)
    return errors_cm


def floor_to_image(floor_point, inverse):
    column, row, weight = inverse @ np.array([floor_point[0], floor_point[1], 1.0])
    if weight <= 0:
        return None
    return (int(round(column / weight)), int(round(row / weight)))


def draw_check(image, image_points, homography, errors_cm):
    check = image.copy()
    thickness = max(1, image.shape[1] // 1200)
    text_size = max(0.6, image.shape[1] / 2000)

    inverse = np.linalg.inv(homography)
    first_floor = FLOOR_POINTS[MARK_NAMES[0]]
    first_weight = (inverse @ np.array([first_floor[0], first_floor[1], 1.0]))[2]
    if first_weight < 0:
        inverse = -inverse

    grid_xs = np.arange(GRID_X[0], GRID_X[1] + 1e-9, GRID_STEP)
    grid_ys = np.arange(GRID_Y[0], GRID_Y[1] + 1e-9, GRID_STEP)
    for grid_x in grid_xs:
        start = floor_to_image((grid_x, GRID_Y[0]), inverse)
        end = floor_to_image((grid_x, GRID_Y[1]), inverse)
        if start is not None and end is not None:
            line_width = thickness
            if abs(grid_x - round(grid_x)) < 1e-6:
                line_width = thickness * 2
            cv2.line(check, start, end, (255, 255, 0), line_width, cv2.LINE_AA)
    for grid_y in grid_ys:
        start = floor_to_image((GRID_X[0], grid_y), inverse)
        end = floor_to_image((GRID_X[1], grid_y), inverse)
        if start is not None and end is not None:
            line_width = thickness
            if abs(grid_y - round(grid_y)) < 1e-6:
                line_width = thickness * 2
            cv2.line(check, start, end, (255, 255, 0), line_width, cv2.LINE_AA)

    for name in MARK_NAMES:
        mark_x, mark_y = image_points[name]
        centre = (int(round(mark_x)), int(round(mark_y)))
        cv2.circle(check, centre, 10 * thickness, (0, 255, 0), 2 * thickness)
        label = f"{name}  {errors_cm[name]:.1f} cm"
        put_label(check, label, (centre[0] + 14 * thickness, centre[1] - 14 * thickness), text_size)

    return check


def load_homography(json_path):
    with open(json_path) as json_file:
        saved = json.load(json_file)
    return np.array(saved["homography"], dtype=np.float64)


def main():
    args = arg_parse()
    image_path = args.image_path
    if not image_path.exists():
        raise FileNotFoundError(f"No calibration at {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise IOError(f"Could not read {image_path}")
    height, width = image.shape[:2]

    json_path = image_path.with_name(image_path.stem + "_floor.json")
    if json_path.exists():
        with open(json_path) as json_file:
            saved = json.load(json_file)
        image_points = {}
        for name in MARK_NAMES:
            image_points[name] = tuple(saved["image_points"][name])
    else:
        image_points = click_marks(image)
        if image_points is None:
            return

    homography = fit_homography(image_points)
    errors_cm = leave_one_out(image_points)

    fitted = image_to_floor([image_points[name] for name in MARK_NAMES], homography)
    fit_errors_cm = {}
    for index, name in enumerate(MARK_NAMES):
        error = np.linalg.norm(fitted[index] - np.array(FLOOR_POINTS[name]))
        fit_errors_cm[name] = float(error * 100)

    all_errors = list(errors_cm.values())
    mean_error = float(np.mean(all_errors))
    worst_error = float(np.max(all_errors))

    for name in MARK_NAMES:
        print(f"  {name}  {errors_cm[name]:5.1f} cm off")
    print(f"Mean {mean_error:.1f} cm, worst {worst_error:.1f} cm")

    saved_image_points = {}
    for name in MARK_NAMES:
        saved_image_points[name] = [float(image_points[name][0]), float(image_points[name][1])]
    saved_floor_points = {}
    for name in MARK_NAMES:
        saved_floor_points[name] = list(FLOOR_POINTS[name])

    output = {
        "image": str(image_path),
        "image_size": [width, height],
        "image_points": saved_image_points,
        "floor_points": saved_floor_points,
        "homography": homography.tolist(),
        "leave_one_out_cm": errors_cm,
        "mean_leave_one_out_cm": mean_error,
        "worst_leave_one_out_cm": worst_error,
        "fit_error_cm": fit_errors_cm,
    }
    with open(json_path, "w") as json_file:
        json.dump(output, json_file, indent=2)

    RESULTS.mkdir(parents=True, exist_ok=True)
    check_path = RESULTS / f"floor_check_{image_path.stem}.jpg"
    check = draw_check(image, image_points, homography, errors_cm)
    cv2.imwrite(str(check_path), check, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"Saved {json_path} and {check_path}")


if __name__ == "__main__":
    main()