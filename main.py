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
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image
from ultralytics import YOLO

from ocr_text import extract_overlay_text

BASE_DIR = Path(__file__).resolve().parent
POTHOLE_WEIGHTS = BASE_DIR / "pothole_best.pt"
CRACK_WEIGHTS = BASE_DIR / "best.pt"

# --- Настройки детекции -----------------------------------------------------
IMG_SIZE = 1280            # крупнее 640: мелкие ямы и тонкие трещины видны лучше
POTHOLE_CONF = 0.25        # порог для ям
CRACK_CONF = 0.30          # порог для трещин (класс слабее, нужен запас)
MIN_CENTER_Y = 0.42        # боксы выше этой доли кадра — небо/кроны, отбрасываем
MIN_BOX_SIZE = 8           # боксы меньше 8x8 px игнорируем
EDGE_MARGIN = 4            # прилипшие к краю кадра мелкие боксы — артефакты
EDGE_ARTIFACT_WIDTH = 0.05 # ...если их ширина меньше 5% кадра
DEDUP_IOU = 0.30           # если трещина наложилась на яму — это дубль

POTHOLE_CLASSES = {"pothole", "potholes", "0"}
CRACK_CLASSES = {"longitudinal crack", "transverse crack", "alligator crack"}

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


def detect(model, image_path: Path, conf: float, allowed) -> list:
    """Возвращает отфильтрованные детекции одной модели."""
    if model is None:
        return []

    result = model.predict(
        source=str(image_path), conf=conf, imgsz=IMG_SIZE, verbose=False
    )[0]
    height = result.orig_shape[0]
    width = result.orig_shape[1]
    detections = []

    for box in result.boxes:
        class_name = normalize_class(model.names[int(box.cls[0])])
        if allowed is not None and class_name not in allowed:
            continue

        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        center_y = (y1 + y2) / 2
        if center_y < MIN_CENTER_Y * height:  # небо, кроны деревьев, капот сверху
            continue
        if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
            continue

        # Мелкий бокс, прилипший к боковому краю кадра, — обычно артефакт обочины.
        at_side = (
            x1 <= EDGE_MARGIN or x2 >= width - EDGE_MARGIN
        )
        if at_side and (x2 - x1) < EDGE_ARTIFACT_WIDTH * width:
            continue

        detections.append(
            {
                "class": class_name,
                "confidence": round(float(box.conf[0]), 2),
                "bbox": [x1, y1, x2, y2],
            }
        )
    return detections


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


def collect_images(target: Path) -> list:
    if target.is_dir():
        return sorted(
            p for p in target.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        )
    return [target]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Поиск ям и трещин на фотографиях дорожного покрытия"
    )
    parser.add_argument(
        "images", nargs="*", default=["images.png"],
        help="файл, папка или несколько файлов (по умолчанию images.png)",
    )
    parser.add_argument("--out", default="output_results", help="папка для результатов")
    parser.add_argument(
        "--conf", type=float, default=None,
        help="порог уверенности для всех классов (по умолчанию 0.25 для ям, 0.30 для трещин)",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="размер входа модели")
    parser.add_argument(
        "--no-cracks", action="store_true", help="не искать трещины, только ямы"
    )
    parser.add_argument(
        "--no-ocr", action="store_true",
        help="не распознавать надпись на фото (быстрее; дата и координаты только из EXIF)",
    )
    args = parser.parse_args()

    if args.imgsz:
        global IMG_SIZE
        IMG_SIZE = args.imgsz

    targets = []
    for item in args.images:
        path = Path(item)
        if not path.exists():
            print(f"Не найдено: {item}")
            continue
        targets.extend(collect_images(path))

    if not targets:
        print("Нечего обрабатывать.")
        return

    for path in targets:
        analyze_image(
            path,
            output_dir=args.out,
            conf=args.conf,
            cracks=not args.no_cracks,
            ocr=not args.no_ocr,
        )


if __name__ == "__main__":
    main()
