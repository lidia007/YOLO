"""Поиск дефектов дорожного покрытия на фотографиях.

Ямы ищет модель ``pothole_best.pt`` (YOLOv8s, один класс — pothole),
трещины — модель ``best.pt`` (YOLOv8s, 5 классов).

Примеры запуска:
    python main.py images.png
    python main.py "фото"
    python main.py "фото" --out результат --conf 0.4
    python main.py "фото" --no-cracks
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# --- Автозапуск в venv ------------------------------------------------------
# Если main.py открыли системным Python (например, двойным кликом), нужных
# библиотек там может не быть. Тогда перезапускаемся интерпретатором из venv.
_BASE = Path(__file__).resolve().parent
_VENV_PYTHON = _BASE / "venv" / "Scripts" / "python.exe"

if (
    __name__ == "__main__"
    and _VENV_PYTHON.exists()
    and Path(sys.executable).resolve() != _VENV_PYTHON.resolve()
    and os.environ.get("ROAD_DETECTOR_VENV") != "1"
):
    import subprocess

    os.environ["ROAD_DETECTOR_VENV"] = "1"
    sys.exit(
        subprocess.call(
            [
                str(_VENV_PYTHON),
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ]
        )
    )

import cv2
import numpy as np
from PIL import ExifTags, Image
from ultralytics import YOLO

from ocr_text import extract_overlay_text, extract_overlay_text_array

BASE_DIR = Path(__file__).resolve().parent
POTHOLE_WEIGHTS = BASE_DIR / "pothole_best.pt"
CRACK_WEIGHTS = BASE_DIR / "best.pt"
VIDEO_DIR = BASE_DIR / "video"
# Что анализируем, если запустить main.py без аргументов
DEFAULT_VIDEO = VIDEO_DIR / "video_road.mp4"

# --- Настройки детекции -----------------------------------------------------
IMG_SIZE = 1280            # крупнее 640: мелкие ямы и тонкие трещины видны лучше
POTHOLE_CONF = 0.25        # порог для ям
CRACK_CONF = 0.30          # порог для трещин (класс слабее, нужен запас)
MIN_CENTER_Y = 0.42        # боксы выше этой доли кадра — небо/кроны, отбрасываем
MIN_BOX_SIZE = 8           # боксы меньше 8x8 px игнорируем
EDGE_MARGIN = 4            # прилипшие к краю кадра мелкие боксы — артефакты
EDGE_ARTIFACT_WIDTH = 0.05 # ...если их ширина меньше 5% кадра
DEDUP_IOU = 0.30           # если трещина наложилась на яму — это дубль

# --- Tiling для видео: мелкие ямы лучше видны на фрагментах ------------------
TILE_ROWS = 2
TILE_COLS = 3
TILE_OVERLAP = 0.15
TILE_UPSCALE = 2
TILE_IMGSZ = 960
ROAD_TOP = 0.35            # выше этой доли кадра — небо и лес, ям там нет

POTHOLE_CLASSES = {"pothole", "potholes", "0"}
CRACK_CLASSES = {"longitudinal crack", "transverse crack", "alligator crack"}

# --- Настройки анализа видео ------------------------------------------------
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}


def _default_target():
    """Видео по умолчанию: video_road.mp4, иначе самый свежий ролик из video\\."""
    if DEFAULT_VIDEO.exists():
        return DEFAULT_VIDEO
    if VIDEO_DIR.is_dir():
        candidates = [
            path
            for path in VIDEO_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ]
        if candidates:
            return max(candidates, key=lambda path: path.stat().st_mtime)
    return None

TRACK_IOU = 0.15          # рамки с таким пересечением — один и тот же дефект
TRACK_CENTER = 0.75       # запасной критерий: смещение центров в размерах рамки
MIN_FRAMES_SEEN = 2       # дефект должен встретиться хотя бы в 2 обработанных кадрах
SINGLE_FRAME_CONF = 0.30  # ...либо один раз, но очень уверенно
# Кадры видео сжатые и смазанные, поэтому пороги ниже, чем для фото;
# от ложных срабатываний защищает подтверждение по нескольким кадрам.
VIDEO_POTHOLE_CONF = 0.12
VIDEO_CRACK_CONF = 0.20
# Слишком крупная «яма» на видео — обычно это склон, кусты или тень
MAX_POTHOLE_AREA = 0.05
# На видео ямы ищем только ниже линии горизонта — выше небо и лес
VIDEO_MIN_CENTER_Y = 0.55

PROBLEM_DESCRIPTIONS = {
    "pothole": "Обнаружена выбоина (яма) на дорожном покрытии",
    "longitudinal crack": "Обнаружена продольная трещина на дороге",
    "transverse crack": "Обнаружена поперечная трещина на дороге",
    "alligator crack": "Обнаружена сетка трещин (разрушение асфальта)",
    "other": "Прочее повреждение покрытия (люк, заплатка, требуется проверка)",
}

SHORT_LABELS = {
    "pothole": "POTHOLE",
    "longitudinal crack": "LONG.CRACK",
    "transverse crack": "TRANS.CRACK",
    "alligator crack": "ALLIGATOR",
    "other": "OTHER",
}

COLORS = {
    "pothole": (0, 0, 255),            # красный
    "longitudinal crack": (0, 165, 255),  # оранжевый
    "transverse crack": (255, 128, 0),    # синий
    "alligator crack": (0, 255, 255),     # жёлтый
    "other": (128, 128, 128),
}


# --- Модели -----------------------------------------------------------------
def _load(path: Path):
    if not path.exists():
        return None
    try:
        return YOLO(str(path))
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось загрузить модель {path.name}: {exc}")
        return None


pothole_model = _load(POTHOLE_WEIGHTS)
crack_model = _load(CRACK_WEIGHTS)

if pothole_model is None and crack_model is None:
    sys.exit(
        "Не найдены веса моделей. Положите pothole_best.pt и/или best.pt "
        f"в папку {BASE_DIR}"
    )
if pothole_model is None:
    print(
        "Внимание: pothole_best.pt не найден — ямы будут искаться моделью best.pt. "
        "Скачать: https://huggingface.co/peterhdd/pothole-detection-yolov8"
    )
if crack_model is None:
    print("Внимание: best.pt не найден — трещины искаться не будут.")


def normalize_class(name: str) -> str:
    """Приводит имя класса модели к единому виду ('0' -> 'pothole')."""
    name = str(name).strip().lower()
    return "pothole" if name in POTHOLE_CLASSES else name


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _raw_boxes(model, source, conf, imgsz=None):
    """Сырые рамки модели без наших фильтров."""
    if model is None:
        return [], 0, 0

    target = source if isinstance(source, np.ndarray) else str(source)
    result = model.predict(
        source=target, conf=conf, imgsz=imgsz or IMG_SIZE, verbose=False
    )[0]
    height = result.orig_shape[0]
    width = result.orig_shape[1]

    items = []
    for box in result.boxes:
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        items.append(
            {
                "class": normalize_class(model.names[int(box.cls[0])]),
                "confidence": round(float(box.conf[0]), 2),
                "bbox": [x1, y1, x2, y2],
            }
        )
    return items, width, height


def _filter_items(items, width, height, allowed=None, max_area=None, min_center_y=None):
    if min_center_y is None:
        min_center_y = MIN_CENTER_Y
    detections = []
    for det in items:
        class_name = det["class"]
        if allowed is not None and class_name not in allowed:
            continue

        x1, y1, x2, y2 = det["bbox"]
        center_y = (y1 + y2) / 2
        if center_y < min_center_y * height:  # небо, кроны деревьев, капот сверху
            continue
        if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
            continue
        if (
            max_area is not None
            and (x2 - x1) * (y2 - y1) > max_area * width * height
        ):
            continue

        # Мелкий бокс, прилипший к боковому краю кадра, — обычно артефакт обочины.
        at_side = x1 <= EDGE_MARGIN or x2 >= width - EDGE_MARGIN
        if at_side and (x2 - x1) < EDGE_ARTIFACT_WIDTH * width:
            continue

        detections.append(det)
    return detections


def detect(
    model, source, conf: float, allowed, max_area=None, imgsz=None, min_center_y=None
) -> list:
    """Возвращает отфильтрованные детекции одной модели.

    ``source`` — путь к фото или готовый кадр (numpy-массив BGR).
    ``max_area`` — максимальная доля кадра, которую может занимать рамка.
    """
    items, width, height = _raw_boxes(model, source, conf, imgsz=imgsz)
    return _filter_items(items, width, height, allowed, max_area, min_center_y)


def _dedup_items(items, threshold=DEDUP_IOU):
    """Убирает наложения, оставляя более уверенную рамку."""
    ordered = sorted(items, key=lambda det: det["confidence"], reverse=True)
    kept = []
    for det in ordered:
        if any(
            det["class"] == other["class"]
            and iou(det["bbox"], other["bbox"]) > threshold
            for other in kept
        ):
            continue
        kept.append(det)
    return kept


def detect_tiled(
    model, frame, conf: float, allowed, max_area=None, min_center_y=None
) -> list:
    """Ищет мелкие дефекты по фрагментам кадра (tiling).

    Кадр режется на сетку с перекрытием, каждый фрагмент увеличивается и
    подаётся модели отдельно. Так мелкие ямы занимают больше пикселей и
    находятся лучше, чем на целом кадре.
    """
    if model is None:
        return []

    height, width = frame.shape[:2]
    top = int(height * ROAD_TOP)
    region = frame[top:]
    region_h, region_w = region.shape[:2]

    items = []
    step_x = region_w / TILE_COLS
    step_y = region_h / TILE_ROWS
    for row in range(TILE_ROWS):
        for col in range(TILE_COLS):
            x1 = int(col * step_x - TILE_OVERLAP * step_x)
            x2 = int((col + 1) * step_x + TILE_OVERLAP * step_x)
            y1 = int(row * step_y - TILE_OVERLAP * step_y)
            y2 = int((row + 1) * step_y + TILE_OVERLAP * step_y)
            x1, x2 = max(0, x1), min(region_w, x2)
            y1, y2 = max(0, y1), min(region_h, y2)

            tile = region[y1:y2, x1:x2]
            if tile.size == 0:
                continue
            big = cv2.resize(
                tile,
                None,
                fx=TILE_UPSCALE,
                fy=TILE_UPSCALE,
                interpolation=cv2.INTER_CUBIC,
            )
            raw, _w, _h = _raw_boxes(model, big, conf, imgsz=TILE_IMGSZ)
            for det in raw:
                bx1, by1, bx2, by2 = det["bbox"]
                det["bbox"] = [
                    bx1 / TILE_UPSCALE + x1,
                    by1 / TILE_UPSCALE + y1 + top,
                    bx2 / TILE_UPSCALE + x1,
                    by2 / TILE_UPSCALE + y1 + top,
                ]
                items.append(det)

    # отдельный крупный фрагмент по центру снизу: большие ямы рядом с машиной
    # иногда разрезаются сеткой на части и теряются
    ex1, ex2 = int(region_w * 0.20), int(region_w * 0.80)
    ey1 = int(region_h * 0.30)
    extra = region[ey1:, ex1:ex2]
    if extra.size:
        big = cv2.resize(
            extra, None, fx=TILE_UPSCALE, fy=TILE_UPSCALE,
            interpolation=cv2.INTER_CUBIC,
        )
        raw, _w, _h = _raw_boxes(model, big, conf, imgsz=TILE_IMGSZ)
        for det in raw:
            bx1, by1, bx2, by2 = det["bbox"]
            det["bbox"] = [
                bx1 / TILE_UPSCALE + ex1,
                by1 / TILE_UPSCALE + ey1 + top,
                bx2 / TILE_UPSCALE + ex1,
                by2 / TILE_UPSCALE + ey1 + top,
            ]
            items.append(det)

    items = _dedup_items(items)
    return _filter_items(items, width, height, allowed, max_area, min_center_y)


def merge_detections(potholes: list, cracks: list) -> list:
    """Объединяет находки двух моделей и убирает наложения."""
    merged = list(potholes)
    for crack in cracks:
        if any(iou(crack["bbox"], hole["bbox"]) > DEDUP_IOU for hole in merged):
            continue
        merged.append(crack)
    merged.sort(key=lambda d: d["confidence"], reverse=True)
    return merged


def draw_detections(image, detections: list):
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["bbox"])
        color = COLORS.get(det["class"], (0, 255, 0))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{SHORT_LABELS.get(det['class'], det['class'])} {det['confidence']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            annotated, (x1, y1 - th - baseline - 4), (x1 + tw + 4, y1), color, -1
        )
        cv2.putText(
            annotated, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return annotated


def save_image(path: Path, image) -> None:
    """Сохранение через imencode — корректно работает с кириллицей в пути."""
    ext = path.suffix.lower() or ".jpg"
    if ext not in (".jpg", ".jpeg", ".png", ".bmp"):
        ext = ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Не удалось закодировать изображение {path}")
    path.write_bytes(buf.tobytes())


# --- EXIF -------------------------------------------------------------------
def _convert_to_degrees(value) -> float:
    d = float(value[0])
    m = float(value[1])
    s = float(value[2])
    return round(d + (m / 60.0) + (s / 3600.0), 6)


def extract_exif_data(image_path: Path) -> dict:
    timestamp = None
    lat = None
    lon = None

    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return {"coordinates": {"lat": None, "lon": None}, "timestamp": None}

            for tag_id, value in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                if tag_name in ("DateTimeOriginal", "DateTime"):
                    timestamp = str(value)

            gps_ifd = exif.get_ifd(34853)
            if gps_ifd:
                gps_data = {
                    ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()
                }
                if "GPSLatitude" in gps_data and "GPSLatitudeRef" in gps_data:
                    lat = _convert_to_degrees(gps_data["GPSLatitude"])
                    if gps_data["GPSLatitudeRef"] != "N":
                        lat = -lat

                if "GPSLongitude" in gps_data and "GPSLongitudeRef" in gps_data:
                    lon = _convert_to_degrees(gps_data["GPSLongitude"])
                    if gps_data["GPSLongitudeRef"] != "E":
                        lon = -lon
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось прочитать EXIF: {exc}")

    return {"coordinates": {"lat": lat, "lon": lon}, "timestamp": timestamp}


# --- Основной сценарий ------------------------------------------------------
def analyze_image(
    image_path, output_dir="output_results", conf=None, cracks=True, ocr=True
):
    image_path = Path(image_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pothole_conf = conf if conf is not None else POTHOLE_CONF
    crack_conf = conf if conf is not None else CRACK_CONF

    if pothole_model is not None:
        potholes = detect(pothole_model, image_path, pothole_conf, POTHOLE_CLASSES)
    elif crack_model is not None:
        potholes = detect(crack_model, image_path, pothole_conf, {"pothole"})
    else:
        potholes = []

    cracks_found = detect(crack_model, image_path, crack_conf, CRACK_CLASSES) if cracks else []
    detections = merge_detections(potholes, cracks_found)

    frame = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if frame is None:
        print(f"Не удалось прочитать изображение: {image_path}")
        return None

    annotated = draw_detections(frame, detections)
    annotated_path = out_path / f"detected_{image_path.name}"
    save_image(annotated_path, annotated)

    meta = extract_exif_data(image_path)

    overlay = (
        extract_overlay_text(image_path)
        if ocr
        else {
            "found": False,
            "engine": None,
            "confidence": None,
            "datetime": None,
            "date": None,
            "time": None,
            "coordinates": None,
            "raw_lines": [],
            "raw_text": "",
        }
    )

    if overlay.get("confidence") != "high":
        overlay["coordinates"] = None
    ocr_coordinates = overlay.get("coordinates")
    timestamp = overlay.get("datetime") or meta["timestamp"]
    coordinates = ocr_coordinates or meta["coordinates"]

    if overlay.get("datetime") or ocr_coordinates:
        meta_source = "image_text"
    elif meta["timestamp"] or meta["coordinates"]["lat"] is not None:
        meta_source = "exif"
    else:
        meta_source = None

    counts = {}
    items = []
    for det in detections:
        class_name = det["class"]
        counts[class_name] = counts.get(class_name, 0) + 1
        x1, y1, x2, y2 = det["bbox"]
        items.append(
            {
                "class": class_name,
                "problem_description": PROBLEM_DESCRIPTIONS.get(
                    class_name, f"Обнаружен дорожный дефект ({class_name})"
                ),
                "confidence": det["confidence"],
                "bbox_pixels": [round(v, 1) for v in (x1, y1, x2, y2)],
            }
        )

    pothole_count = counts.get("pothole", 0)
    crack_count = sum(v for k, v in counts.items() if k in CRACK_CLASSES)
    if items:
        parts = []
        if pothole_count:
            parts.append(f"ям: {pothole_count}")
        if crack_count:
            parts.append(f"трещин: {crack_count}")
        summary = (
            f"На участке дороги выявлено дефектов: {len(items)} "
            f"({', '.join(parts)})."
        )
    else:
        summary = "Дефектов дорожного покрытия не обнаружено."

    report = {
        "source_image": str(image_path),
        "annotated_image": str(annotated_path),
        "timestamp": timestamp,
        "coordinates": coordinates,
        "meta_source": meta_source,
        "text_on_image": overlay,
        "defects_found": len(items),
        "summary": summary,
        "class_counts": counts,
        "thresholds": {
            "pothole": pothole_conf,
            "crack": crack_conf if cracks else "disabled",
            "img_size": IMG_SIZE,
        },
        "models": {
            "potholes": POTHOLE_WEIGHTS.name if pothole_model is not None else None,
            "cracks": CRACK_WEIGHTS.name if cracks and crack_model is not None else None,
        },
        "detections": items,
    }

    json_path = out_path / f"{image_path.stem}_report.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[{image_path.name}] {summary}")
    if overlay.get("datetime"):
        print(f"  дата и время с фото: {overlay['datetime']}")
    if overlay.get("coordinates"):
        coords = overlay["coordinates"]
        print(f"  координаты с фото: {coords['lat']}, {coords['lon']}")
    print(f"  фото: {annotated_path}")
    print(f"  отчёт: {json_path}")
    return report


# --- Видео -------------------------------------------------------------------
def _open_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap
    # запасной вариант для путей с не-ASCII символами
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 32768)
        if length:
            cap = cv2.VideoCapture(buf.value)
            if cap.isOpened():
                return cap
    except Exception:  # noqa: BLE001
        pass
    return None


def _center(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _parse_stamp(value):
    if not value:
        return None
    for fmt in ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _frame_stamp(base, base_index, index, fps):
    if base is None or not fps:
        return None
    return base + timedelta(seconds=(index - base_index) / fps)


def _stamp_text(value):
    return value.strftime("%d.%m.%Y %H:%M:%S") if value else None


def _video_stamp(index, fps):
    """Время внутри ролика: 1200-й кадр при 30 fps -> t00-40."""
    seconds = int(index / fps) if fps else 0
    return f"t{seconds // 60:02d}-{seconds % 60:02d}"


def _new_track(detection, index, stamp):
    return {
        "class": detection["class"],
        "count": 0,
        "first_index": index,
        "last_index": index,
        "first_stamp": stamp,
        "last_stamp": stamp,
        "last_bbox": detection["bbox"],
        "best_conf": 0.0,
        "best_bbox": detection["bbox"],
        "best_index": index,
        "best_stamp": stamp,
        "screenshot": None,
    }


def _update_track(track, detection, index, stamp):
    track["count"] += 1
    track["last_index"] = index
    track["last_stamp"] = stamp
    track["last_bbox"] = detection["bbox"]

    if detection["confidence"] > track["best_conf"] or (
        detection["confidence"] == track["best_conf"]
        and _box_area(detection["bbox"]) > _box_area(track["best_bbox"])
    ):
        track["best_conf"] = detection["confidence"]
        track["best_bbox"] = detection["bbox"]
        track["best_index"] = index
        track["best_stamp"] = stamp


def _find_track(detection, tracks, used):
    """Ищет тот же дефект в предыдущих кадрах: сначала по пересечению, потом по центру."""
    best, best_iou = None, 0.0
    for track in tracks:
        if track["class"] != detection["class"] or id(track) in used:
            continue
        score = iou(detection["bbox"], track["last_bbox"])
        if score > best_iou:
            best, best_iou = track, score

    if best is not None and best_iou >= TRACK_IOU:
        return best

    # кадры обрабатываются не подряд, поэтому рамка успевает сместиться
    dcx, dcy = _center(detection["bbox"])
    best, best_dist = None, 1e9
    for track in tracks:
        if track["class"] != detection["class"] or id(track) in used:
            continue
        tcx, tcy = _center(track["last_bbox"])
        size = max(
            detection["bbox"][2] - detection["bbox"][0],
            detection["bbox"][3] - detection["bbox"][1],
            track["last_bbox"][2] - track["last_bbox"][0],
            track["last_bbox"][3] - track["last_bbox"][1],
            1.0,
        )
        dist = ((dcx - tcx) ** 2 + (dcy - tcy) ** 2) ** 0.5 / size
        if dist < TRACK_CENTER and dist < best_dist:
            best, best_dist = track, dist
    return best


def _draw_stamp(frame, stamp):
    """Подписывает кадр временем, чтобы скриншот был понятен без видео."""
    if stamp is None:
        return frame
    text = stamp.strftime("%d.%m.%Y %H:%M:%S")
    scale = max(0.5, frame.shape[1] / 1400.0)
    thickness = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    x = 10
    y = th + 12
    cv2.rectangle(
        frame, (x - 4, y - th - baseline - 4), (x + tw + 4, y + baseline),
        (0, 0, 0), -1,
    )
    cv2.putText(
        frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
        (255, 255, 255), thickness, cv2.LINE_AA,
    )
    return frame


def _sample_overlay(cap, frame_count):
    """Читает надпись на нескольких опорных кадрах, пока не найдёт время."""
    positions = sorted({0, frame_count // 2, max(0, frame_count - 2)})
    for index in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            continue
        overlay = extract_overlay_text_array(frame)
        if overlay.get("datetime") or overlay.get("coordinates"):
            return overlay, index
    return None, None


def _confirmed_count(tracks, min_frames):
    return sum(
        1
        for track in tracks
        if track["count"] >= min_frames or track["best_conf"] >= SINGLE_FRAME_CONF
    )


def _write_progress(path, processed, total, defects):
    if not path:
        return
    try:
        Path(path).write_text(
            json.dumps({
                "processed": processed,
                "total": total,
                "defects": defects,
            }),
            encoding="utf-8",
        )
    except OSError:
        pass


def analyze_video(
    video_path,
    output_dir="output_results",
    conf=None,
    cracks=True,
    ocr=True,
    stride=None,
    save_frames=True,
    min_frames=MIN_FRAMES_SEEN,
    progress_file=None,
):
    video_path = Path(video_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = _open_video(video_path)
    if cap is None:
        print(f"Не удалось открыть видео: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps if fps else 0.0

    if not stride:
        # по умолчанию ~3 обработанных кадра в секунду
        stride = max(1, int(round(fps / 3))) if fps else 5

    pothole_conf = conf if conf is not None else VIDEO_POTHOLE_CONF
    crack_conf = conf if conf is not None else VIDEO_CRACK_CONF

    expected = (total + stride - 1) // stride if total else 0
    print(
        f"[{video_path.name}] {width}x{height}, {duration:.0f} c, "
        f"шаг {stride}, кадров к обработке: {expected}",
        flush=True,
    )
    _write_progress(progress_file, 0, expected, 0)

    overlay, base_index = (None, None)
    if ocr:
        print("  читаю надпись на кадре...", flush=True)
        overlay, base_index = _sample_overlay(cap, total)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    overlay = overlay or {
        "found": False,
        "engine": None,
        "confidence": None,
        "datetime": None,
        "date": None,
        "time": None,
        "coordinates": None,
        "raw_lines": [],
        "raw_text": "",
    }
    if overlay.get("confidence") != "high":
        overlay["coordinates"] = None
    base_stamp = _parse_stamp(overlay.get("datetime"))
    base_index = base_index or 0

    tracks = []
    processed = 0
    index = 0
    started = time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % stride != 0:
            index += 1
            continue

        potholes = detect_tiled(
            pothole_model,
            frame,
            pothole_conf,
            POTHOLE_CLASSES,
            max_area=MAX_POTHOLE_AREA,
            min_center_y=VIDEO_MIN_CENTER_Y,
        )
        cracks_found = (
            detect(
                crack_model,
                frame,
                crack_conf,
                CRACK_CLASSES,
                min_center_y=VIDEO_MIN_CENTER_Y,
            )
            if cracks and crack_model is not None
            else []
        )
        detections = merge_detections(potholes, cracks_found)
        stamp = _frame_stamp(base_stamp, base_index, index, fps)

        used = set()
        for detection in detections:
            track = _find_track(detection, tracks, used)
            if track is None:
                track = _new_track(detection, index, stamp)
                tracks.append(track)
            _update_track(track, detection, index, stamp)
            used.add(id(track))

        processed += 1
        if processed % 10 == 0:
            confirmed = _confirmed_count(tracks, min_frames)
            print(
                f"  {processed}/{expected} кадров | дефектов: {confirmed} | "
                f"{time.monotonic() - started:.0f} c",
                flush=True,
            )
            _write_progress(progress_file, processed, expected, confirmed)
        index += 1

    _write_progress(
        progress_file, processed, expected, _confirmed_count(tracks, min_frames)
    )
    cap.release()

    tracks = [
        track
        for track in tracks
        if track["count"] >= min_frames
        or track["best_conf"] >= SINGLE_FRAME_CONF
    ]
    tracks.sort(key=lambda track: (-track["best_conf"], track["first_index"]))

    frames_dir = out_path / f"{video_path.stem}_frames"
    if save_frames and tracks:
        frames_dir.mkdir(parents=True, exist_ok=True)
        writer_cap = _open_video(video_path)
        if writer_cap is not None:
            for number, track in enumerate(tracks, 1):
                writer_cap.set(cv2.CAP_PROP_POS_FRAMES, track["best_index"])
                ok, frame = writer_cap.read()
                if not ok:
                    continue
                shot_potholes = detect_tiled(
                    pothole_model,
                    frame,
                    pothole_conf,
                    POTHOLE_CLASSES,
                    max_area=MAX_POTHOLE_AREA,
                    min_center_y=VIDEO_MIN_CENTER_Y,
                )
                shot_cracks = (
                    detect(
                        crack_model,
                        frame,
                        crack_conf,
                        CRACK_CLASSES,
                        min_center_y=VIDEO_MIN_CENTER_Y,
                    )
                    if cracks and crack_model is not None
                    else []
                )
                frame_detections = merge_detections(shot_potholes, shot_cracks)
                if not frame_detections:
                    frame_detections = [
                        {
                            "class": track["class"],
                            "confidence": track["best_conf"],
                            "bbox": track["best_bbox"],
                        }
                    ]
                if ocr:
                    frame_overlay = extract_overlay_text_array(frame)
                    exact_stamp = _parse_stamp(frame_overlay.get("datetime"))
                    if exact_stamp is not None:
                        track["best_stamp"] = exact_stamp
                    track["best_coordinates"] = (
                        frame_overlay.get("coordinates")
                        if frame_overlay.get("confidence") == "high"
                        else None
                    )
                annotated = draw_detections(frame, frame_detections)
                slug = track["class"].replace(" ", "-")
                when = (
                    track["best_stamp"].strftime("%H-%M-%S")
                    if track["best_stamp"]
                    else _video_stamp(track["best_index"], fps)
                )
                name = f"defect_{number:03d}_{slug}_{when}.jpg"
                save_image(frames_dir / name, annotated)
                track["screenshot"] = str(frames_dir / name)
            writer_cap.release()

    counts = {}
    items = []
    for number, track in enumerate(tracks, 1):
        counts[track["class"]] = counts.get(track["class"], 0) + 1
        items.append(
            {
                "id": number,
                "class": track["class"],
                "problem_description": PROBLEM_DESCRIPTIONS.get(
                    track["class"], f"Обнаружен дорожный дефект ({track['class']})"
                ),
                "confidence": round(track["best_conf"], 2),
                "frames_seen": track["count"],
                "video_first_sec": (
                    round(track["first_index"] / fps, 1) if fps else None
                ),
                "video_last_sec": (
                    round(track["last_index"] / fps, 1) if fps else None
                ),
                "best_frame": track["best_index"],
                "best_time": _stamp_text(track["best_stamp"]),
                "video_time_sec": (
                    round(track["best_index"] / fps, 1) if fps else None
                ),
                "coordinates": track.get("best_coordinates"),
                "bbox_pixels": [round(v, 1) for v in track["best_bbox"]],
                "screenshot": track["screenshot"],
            }
        )

    pothole_count = counts.get("pothole", 0)
    crack_count = sum(v for k, v in counts.items() if k in CRACK_CLASSES)
    if items:
        parts = []
        if pothole_count:
            parts.append(f"ям: {pothole_count}")
        if crack_count:
            parts.append(f"трещин: {crack_count}")
        summary = (
            f"На видео обнаружено уникальных дефектов: {len(items)} "
            f"({', '.join(parts)})."
        )
    else:
        summary = "На видео дефектов дорожного покрытия не обнаружено."

    report = {
        "source_video": str(video_path),
        "fps": round(fps, 2),
        "duration_sec": round(duration, 1),
        "width": width,
        "height": height,
        "frame_step": stride,
        "frames_total": total,
        "frames_processed": processed,
        "timestamp": overlay.get("datetime"),
        "coordinates": overlay.get("coordinates"),
        "meta_source": (
            "image_text"
            if overlay.get("datetime") or overlay.get("coordinates")
            else None
        ),
        "text_on_image": overlay,
        "defects_found": len(items),
        "summary": summary,
        "class_counts": counts,
        "output_frames_dir": str(frames_dir) if save_frames and tracks else None,
        "thresholds": {
            "pothole": pothole_conf,
            "crack": crack_conf if cracks else "disabled",
            "img_size": IMG_SIZE,
            "min_frames_seen": min_frames,
            "single_frame_conf": SINGLE_FRAME_CONF,
        },
        "models": {
            "potholes": POTHOLE_WEIGHTS.name if pothole_model is not None else None,
            "cracks": CRACK_WEIGHTS.name if cracks and crack_model is not None else None,
        },
        "unique_defects": items,
    }

    json_path = out_path / f"{video_path.stem}_report.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[{video_path.name}] {summary}")
    print(f"  кадров обработано: {processed} из {total} (шаг {stride})")
    if overlay.get("datetime"):
        print(f"  время с видео: {overlay['datetime']}")
    if items and frames_dir.exists():
        print(f"  скриншоты: {frames_dir}")
    print(f"  отчёт: {json_path}")
    return report


def collect_images(target: Path) -> list:
    """Файлы в папке: и фото, и видео."""
    if target.is_dir():
        return sorted(
            p for p in target.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} | VIDEO_EXTENSIONS
        )
    return [target]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Поиск ям и трещин на фотографиях и видео с дорожным покрытием"
    )
    parser.add_argument(
        "images", nargs="*", default=None,
        help="файл, папка или несколько файлов; без аргументов — video\\rutube-video.mp4",
    )
    parser.add_argument("--out", default="output_results", help="папка для результатов")
    parser.add_argument(
        "--conf", type=float, default=None,
        help="порог уверенности (фото: 0.25 ямы и 0.30 трещины; видео: 0.15 и 0.20)",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="размер входа модели")
    parser.add_argument(
        "--no-cracks", action="store_true", help="не искать трещины, только ямы"
    )
    parser.add_argument(
        "--no-ocr", action="store_true",
        help="не распознавать надпись (быстрее; дата и координаты только из EXIF)",
    )
    parser.add_argument(
        "--stride", type=int, default=None,
        help="для видео: каждый N-й кадр (по умолчанию ~3 кадра в секунду)",
    )
    parser.add_argument(
        "--min-frames", type=int, default=MIN_FRAMES_SEEN,
        help="для видео: сколько обработанных кадров должен встретиться дефект (по умолчанию 2)",
    )
    parser.add_argument(
        "--no-frames", action="store_true", help="для видео: не сохранять скриншоты кадров"
    )
    parser.add_argument(
        "--progress-file", default=None,
        help="для видео: файл, в который писать прогресс обработки (JSON)",
    )
    args = parser.parse_args()

    if not args.images:
        target = _default_target()
        if target is None:
            print(f"Не найдено видео: положите ролик в папку {VIDEO_DIR}")
            print("Или укажите путь: python main.py путь\\к\\видео.mp4")
            return
        args.images = [str(target)]
        print(f"Файл по умолчанию: {target}")

    if args.imgsz:
        global IMG_SIZE
        IMG_SIZE = args.imgsz

    images, videos = [], []
    for item in args.images:
        path = Path(item)
        if not path.exists():
            print(f"Не найдено: {item}")
            continue
        for found in collect_images(path):
            if found.suffix.lower() in VIDEO_EXTENSIONS:
                videos.append(found)
            else:
                images.append(found)

    if not images and not videos:
        print("Нечего обрабатывать.")
        return

    for path in images:
        analyze_image(
            path,
            output_dir=args.out,
            conf=args.conf,
            cracks=not args.no_cracks,
            ocr=not args.no_ocr,
        )

    for path in videos:
        if args.stride is not None and args.stride < 1:
            print("Шаг кадров должен быть >= 1")
            return
        analyze_video(
            path,
            output_dir=args.out,
            conf=args.conf,
            cracks=not args.no_cracks,
            ocr=not args.no_ocr,
            stride=args.stride,
            save_frames=not args.no_frames,
            min_frames=max(1, args.min_frames),
            progress_file=args.progress_file,
        )


if __name__ == "__main__":
    main()
