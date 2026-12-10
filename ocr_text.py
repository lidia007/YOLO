"""Распознавание служебной надписи на фото (дата, время, координаты).

Надпись обычно впечатана в верхнюю или нижнюю часть кадра. Модуль вырезает
эти полосы, готовит несколько вариантов изображения (обычный кадр разного
масштаба и цветовые маски) и распознаёт их через easyocr. Из распознанных
строк выбираются дата, время и координаты.

Чтобы распознавание не «фантазировало» на фото без надписи, результат
проверяется: значения должны попадать в допустимые диапазоны, а одиночные
случайные совпадения отсекаются голосованием нескольких вариантов.

Если easyocr не установлен, модуль возвращает пустой результат — анализ
фото продолжает работать, а дата и координаты берутся из EXIF.
"""

import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Доли кадра, в которых ищем надпись
BAND_TOP = 0.32
BAND_BOTTOM = 0.34
# Слишком широкие полосы не увеличиваем: распознавание становится медленным
MAX_OCR_WIDTH = 1500
# Строки с меньшей уверенностью считаем мусором
MIN_LINE_CONF = 0.30
# Одиночное чтение принимаем, только если строка прочитана очень уверенно
CONF_FOR_SINGLE = 0.50

CYRILLIC_TO_LATIN = str.maketrans(
    {
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
        "О": "O", "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X",
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    }
)

# Похожие на цифры символы, которые OCR путает в числах: "J0" -> "10"
DIGIT_LOOKALIKES = str.maketrans(
    {
        "O": "0", "o": "0", "D": "0",
        "t": "1", "T": "1", "l": "1", "I": "1", "|": "1", "J": "1", "j": "1",
        "S": "5", "s": "5", "B": "8", "b": "8",
        "Z": "2", "z": "2", "g": "9",
    }
)

# Тройка чисел: "10:14:25", "10.14.25", "10.12.2026"
TRIPLET_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*([.:/\-])\s*(\d{1,2})\s*([.:/\-])\s*(\d{2,4})(?!\d)"
)
# Дата с годом впереди: "2022/09/15"
YMD_RE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{1,2})(?!\d)"
)
# Пара координат: "55.755833N 37.617778E"
COORD_PAIR_RE = re.compile(
    r"(?<!\d)(\d{1,3}[.,]\d{4,7})\s*°?\s*([NS])[^0-9]{0,12}?"
    r"(\d{1,3}[.,]\d{4,7})\s*°?\s*([EW])",
    re.IGNORECASE,
)
# Координаты в градусах-минутах-секундах: N 62°03'47.6" E 151°51'30.1"
DMS_SYMBOL_PAIR_RE = re.compile(
    r"([NS])\s*(\d{1,3})\s*[°ºo]\s*(\d{1,2})\s*['’′]\s*(\d{1,2}(?:[.,]\d+)?)\s*[\"”″]?"
    r"[^0-9A-Za-z]{0,12}([EW])\s*(\d{1,3})\s*[°ºo]\s*(\d{1,2})\s*['’′]\s*(\d{1,2}(?:[.,]\d+)?)",
    re.IGNORECASE,
)
# То же без символов: "N 620347.6 E 1515130.1", "N61*4923.1E1521337.2"
DMS_GLUED_PAIR_RE = re.compile(
    r"([NS])\s*(\d{1,3})[^0-9A-Za-z]{0,2}(\d{2})[^0-9A-Za-z]{0,2}(\d{2}(?:[.,]\d+)?)"
    r"[^0-9A-Za-z]{0,12}([EW])\s*(\d{1,3})[^0-9A-Za-z]{0,2}(\d{2})[^0-9A-Za-z]{0,2}"
    r"(\d{2}(?:[.,]\d+)?)",
    re.IGNORECASE,
)
# Число перед буквой стороны света без десятичной точки: "37617778E"
HEMI_NUMBER_RE = re.compile(r"(?<!\d)(\d{5,8})\s*°?\s*([NSEW])\b", re.IGNORECASE)
# Время без секунд: "10:14"
COLON_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")

_READER = None


def _get_reader():
    """Ленивая инициализация easyocr: модели грузятся один раз на процесс."""
    global _READER
    try:
        if _READER is None:
            import easyocr

            _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception:  # noqa: BLE001
        return None
    return _READER


_RAPID = None


def _get_rapid():
    """Ленивая инициализация RapidOCR (PP-OCR): быстрее и точнее на мелком тексте."""
    global _RAPID
    try:
        if _RAPID is None:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID = RapidOCR()
    except Exception:  # noqa: BLE001
        return None
    return _RAPID


def _rapid_recognize(engine, image: np.ndarray) -> list:
    try:
        result, _elapsed = engine(image)
    except Exception:  # noqa: BLE001
        return []
    lines = []
    for _box, text, score in result or []:
        text = str(text).strip()
        if text and float(score) >= 0.50:
            lines.append((text, round(float(score), 2)))
    return lines


def _read_image(path: Path):
    try:
        return cv2.imdecode(
            np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
    except Exception:  # noqa: BLE001
        return None


def _bands(image: np.ndarray) -> list:
    height = image.shape[0]
    top = image[: int(height * BAND_TOP), :]
    bottom = image[int(height * (1 - BAND_BOTTOM)) :, :]
    return [band for band in (top, bottom) if band.size > 0]


def _upscale(image: np.ndarray, factor: float) -> np.ndarray:
    return cv2.resize(
        image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
    )


def _color_masks(band: np.ndarray) -> dict:
    """Маски цветного текста: зелёный, белый, жёлтый, красный."""
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    masks = {
        "green": cv2.inRange(hsv, (30, 60, 40), (100, 255, 255)),
        "white": ((s < 60) & (v > 185)).astype(np.uint8) * 255,
        "yellow": cv2.inRange(hsv, (18, 80, 80), (35, 255, 255)),
        "red": cv2.inRange(hsv, (0, 90, 60), (12, 255, 255))
        | cv2.inRange(hsv, (168, 90, 60), (180, 255, 255)),
    }
    result = {}
    for name, mask in masks.items():
        inked = int(mask.sum() / 255)
        # мало пикселей — текста нет; много — это фон, а не надпись
        if 40 <= inked <= 0.3 * mask.size:
            result[name] = 255 - mask  # чёрный текст на белом фоне
    return result


def _views(band: np.ndarray) -> list:
    """Варианты одной полосы, которые отдаём распознавателю."""
    views = [band]
    if band.shape[1] * 2 <= MAX_OCR_WIDTH:
        views.append(_upscale(band, 2))
    views.extend(_color_masks(band).values())
    return views


def _recognize(reader, image: np.ndarray) -> list:
    try:
        result = reader.readtext(image, detail=1, paragraph=False)
    except Exception:  # noqa: BLE001
        return []
    lines = []
    for _bbox, text, conf in result:
        text = str(text).strip()
        if text and float(conf) >= MIN_LINE_CONF:
            lines.append((text, round(float(conf), 2)))
    return lines


def _hemi_repl(match):
    """Вставляет десятичную точку в число перед буквой стороны света."""
    digits, hemi = match.group(1), match.group(2).upper()
    if len(digits) in (7, 8):
        return f"{digits[:-6]}.{digits[-6:]}{hemi}"
    return match.group(0)


def _normalize(text: str) -> str:
    text = text.translate(CYRILLIC_TO_LATIN)
    # OCR иногда склеивает дату и время без пробела:
    # "10:14:2510.12.2026", "2022/09/1519:09:30", "10/08/201109:09:19"
    text = re.sub(
        r"(\d{1,2}:\d{2}(?::\d{2})?)(?=\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4})",
        r"\1 ",
        text,
    )
    text = re.sub(
        r"((?:19|20)\d{2}[/.\-]\d{1,2}[/.\-]\d{1,2})(?=\d{1,2}:\d{2})",
        r"\1 ",
        text,
    )
    text = re.sub(
        r"(\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4})(?=\d{1,2}:\d{2})",
        r"\1 ",
        text,
    )
    # ...и скорость сразу после времени: "19:09:3080kmh"
    text = re.sub(
        r"(\d{1,2}:\d{2}(?::\d{2})?)(?=\d{2,3}\s*km)", r"\1 ", text, flags=re.IGNORECASE
    )
    # пробелы вокруг разделителей: "37 . 61 77" -> "37.6177"
    for _ in range(2):
        text = re.sub(r"(?<=\d)\s+([.,:])", r"\1", text)
        text = re.sub(r"([.,:])\s+(?=\d)", r"\1", text)
    # в словах с цифрами заменяем похожие буквы: "J0" -> "10", "S5" -> "55"
    text = re.sub(
        r"\S*\d\S*", lambda m: m.group(0).translate(DIGIT_LOOKALIKES), text
    )
    # OCR часто путает M и N в обозначении широты: "55.7M" -> "55.7N"
    text = re.sub(r"(?<=[\d.,])\s*M\b", "N", text)
    # "37617778E" -> "37.617778E"
    text = HEMI_NUMBER_RE.sub(_hemi_repl, text)
    # проставляем пробел перед координатой после буквы стороны света
    text = re.sub(r"(?<=[NSEW])(?=\d)", " ", text, flags=re.IGNORECASE)
    return text.strip()


def _valid_time(hh: int, mm: int, ss: int) -> bool:
    return 0 <= hh < 24 and 0 <= mm < 60 and 0 <= ss < 60


def _valid_date(dd: int, mm: int, yy: int) -> bool:
    return 1 <= dd <= 31 and 1 <= mm <= 12 and 2000 <= yy <= 2100


def _dms_to_degrees(deg, minutes, seconds, hemisphere: str):
    value = float(deg) + float(minutes) / 60.0 + float(str(seconds).replace(",", ".")) / 3600.0
    if hemisphere.upper() in ("S", "W"):
        value = -value
    return value


def _valid_dms(deg, minutes, seconds, limit: float) -> bool:
    try:
        d, m, s = int(deg), int(minutes), float(str(seconds).replace(",", "."))
    except (TypeError, ValueError):
        return False
    return 0 <= d <= limit and 0 <= m < 60 and 0 <= s < 60


def _extract_coords(text: str) -> tuple:
    """Вытаскивает пары координат (десятичные или градусы-минуты-секунды)."""
    found = []

    # 1. Градусы-минуты-секунды: N 62°03'47.6" E 151°51'30.1"
    for regex in (DMS_SYMBOL_PAIR_RE, DMS_GLUED_PAIR_RE):
        for match in regex.finditer(text):
            if not (
                _valid_dms(match.group(2), match.group(3), match.group(4), 90)
                and _valid_dms(match.group(6), match.group(7), match.group(8), 180)
            ):
                continue
            lat = _dms_to_degrees(
                match.group(2), match.group(3), match.group(4), match.group(1)
            )
            lon = _dms_to_degrees(
                match.group(6), match.group(7), match.group(8), match.group(5)
            )
            found.append((round(lat, 6), round(lon, 6)))
        if found:
            return found, regex.sub(" ", text)

    # 2. Десятичные градусы: 55.755833N 37.617778E
    for match in COORD_PAIR_RE.finditer(text):
        lat = float(match.group(1).replace(",", "."))
        lon = float(match.group(3).replace(",", "."))
        if match.group(2).upper() == "S":
            lat = -lat
        if match.group(4).upper() == "W":
            lon = -lon
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            found.append((round(lat, 6), round(lon, 6)))
    return found, COORD_PAIR_RE.sub(" ", text)


def _extract_ymd(text: str) -> tuple:
    """Дата с годом впереди: 2022/09/15 -> 15.09.2022."""
    found = []
    for match in YMD_RE.finditer(text):
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if _valid_date(day, month, year):
            found.append(f"{day:02d}.{month:02d}.{year}")
    return found, YMD_RE.sub(" ", text)


def _classify_triplets(text: str) -> tuple:
    """Разбирает тройки чисел на даты и время.

    Одна и та же запись с точками может быть и датой, и временем
    («10.12.25»), поэтому решение принимается с учётом всей строки:
    если рядом есть дата с четырёхзначным годом, то короткая тройка —
    это время, и наоборот.
    """
    matches = []
    has_full_date = False
    for match in TRIPLET_RE.finditer(text):
        a = int(match.group(1))
        b = int(match.group(3))
        raw_c = match.group(5)
        c = int(raw_c)
        yy = c + 2000 if c < 100 else c
        is_date = _valid_date(a, b, yy)
        is_time = _valid_time(a, b, c) and len(raw_c) != 4
        matches.append((match, a, b, c, yy, is_date, is_time, match.group(2)))
        if len(raw_c) == 4 and is_date:
            has_full_date = True

    dates, times = [], []
    for match, a, b, c, yy, is_date, is_time, sep in matches:
        if len(match.group(5)) == 4:
            if is_date:
                dates.append(f"{a:02d}.{b:02d}.{yy}")
            continue
        if is_time and not is_date:
            times.append(f"{a:02d}:{b:02d}:{c:02d}")
        elif is_date and not is_time:
            dates.append(f"{a:02d}.{b:02d}.{yy}")
        elif is_time and is_date:
            if has_full_date or sep == ":":
                times.append(f"{a:02d}:{b:02d}:{c:02d}")
            else:
                dates.append(f"{a:02d}.{b:02d}.{yy}")

    return times, dates, TRIPLET_RE.sub(" ", text)


def _extract_colon_times(text: str) -> list:
    found = []
    for match in COLON_TIME_RE.finditer(text):
        hh, mm = int(match.group(1)), int(match.group(2))
        ss = int(match.group(3)) if match.group(3) else 0
        if _valid_time(hh, mm, ss):
            found.append(f"{hh:02d}:{mm:02d}:{ss:02d}")
    return found


def _glued_candidates(text: str) -> list:
    """Разбирает слипшиеся цифры, когда OCR потерял разделители.

    Например, «10 14 2510 12 2026» -> время 10:14:25 и дата 10.12.2026.
    """
    digits = re.sub(r"\D", "", text)
    if len(digits) not in (12, 14):
        return []

    time_part, date_part = digits[:6], digits[6:]
    try:
        hh, mm, ss = int(time_part[:2]), int(time_part[2:4]), int(time_part[4:6])
        dd, mo, yy = int(date_part[:2]), int(date_part[2:4]), int(date_part[4:])
        if len(date_part) == 6:
            yy += 2000
        elif not _valid_date(dd, mo, yy):
            yy, mo, dd = int(date_part[:4]), int(date_part[4:6]), int(date_part[6:])
    except ValueError:
        return []

    if _valid_time(hh, mm, ss) and _valid_date(dd, mo, yy):
        return [(f"{dd:02d}.{mo:02d}.{yy}", f"{hh:02d}:{mm:02d}:{ss:02d}")]
    return []


def _parse_lines(lines: list) -> dict:
    """Разбирает распознанные строки и выбирает согласованные значения."""
    datetime_votes = Counter()
    time_votes = Counter()
    date_votes = Counter()
    coord_votes = Counter()
    coord_conf = {}

    for text, conf in lines:
        normalized = _normalize(text)

        coords, rest = _extract_coords(normalized)
        for lat, lon in coords:
            coord_votes[(lat, lon)] += 1
            coord_conf[(lat, lon)] = max(coord_conf.get((lat, lon), 0.0), conf)

        ymd_dates, rest = _extract_ymd(rest)
        times, dates, rest = _classify_triplets(rest)
        dates = ymd_dates + dates
        if not times and not dates:
            times = _extract_colon_times(rest)

        for value in dates:
            date_votes[value] += 1
        for value in times:
            time_votes[value] += 1
        if dates and times:
            datetime_votes[f"{dates[0]} {times[0]}"] += 1

        if not coords and not dates and not times:
            for glued_date, glued_time in _glued_candidates(normalized):
                date_votes[glued_date] += 1
                time_votes[glued_time] += 1
                datetime_votes[f"{glued_date} {glued_time}"] += 1

    datetime_value = None
    date_value = None
    time_value = None

    if datetime_votes:
        datetime_value = datetime_votes.most_common(1)[0][0]
        date_value, time_value = datetime_value.split(" ", 1)
    else:
        if date_votes and date_votes.most_common(1)[0][1] >= 2:
            date_value = date_votes.most_common(1)[0][0]
        if time_votes and time_votes.most_common(1)[0][1] >= 2:
            time_value = time_votes.most_common(1)[0][0]
        if date_value and time_value:
            datetime_value = f"{date_value} {time_value}"

    coordinates = None
    coord_confidence = 0.0
    if coord_votes:
        best, votes = coord_votes.most_common(1)[0]
        best_conf = coord_conf.get(best, 0.0)
        if votes >= 2 or best_conf >= CONF_FOR_SINGLE:
            coordinates = {"lat": best[0], "lon": best[1]}
            coord_confidence = best_conf

    if coordinates and coord_confidence >= CONF_FOR_SINGLE:
        confidence = "high"
    elif datetime_value or coordinates:
        confidence = "low"
    else:
        confidence = None

    return {
        "datetime": datetime_value,
        "date": date_value,
        "time": time_value,
        "coordinates": coordinates,
        "confidence": confidence,
    }


def extract_overlay_text(image_path) -> dict:
    """Пытается прочитать впечатанные в кадр дату, время и координаты."""
    return _analyze_image(_read_image(Path(image_path)))


def extract_overlay_text_array(image) -> dict:
    """То же, но для готового кадра (numpy-массив BGR)."""
    return _analyze_image(image)


def _analyze_image(image) -> dict:
    empty = {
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

    if image is None:
        return empty

    lines = []
    parsed = None
    engines = []

    rapid = _get_rapid()
    if rapid is not None:
        engines.append("rapidocr")
        lines.extend(_rapid_recognize(rapid, image))
        parsed = _parse_lines(lines)
        # мелкий текст лучше читается на увеличенной полосе
        if not parsed["datetime"]:
            for band in _bands(image):
                lines.extend(_rapid_recognize(rapid, band))
            parsed = _parse_lines(lines)

    # easyocr — запасной движок, если RapidOCR не смог разобрать время
    if (not parsed or not parsed["datetime"]) and (lines or rapid is None):
        reader = _get_reader()
        if reader is not None:
            engines.append("easyocr")
            for band in _bands(image):
                for view in _views(band):
                    lines.extend(_recognize(reader, view))
                    parsed = _parse_lines(lines)
                    # нашли дату и время — координаты пробуем дальше не тратить
                    if parsed["datetime"] and parsed["coordinates"]:
                        break
                if parsed and parsed["datetime"] and parsed["coordinates"]:
                    break

    if parsed is None:
        parsed = _parse_lines(lines)

    texts = [text for text, _conf in lines][:25]
    return {
        **empty,
        **parsed,
        "found": bool(parsed["datetime"] or parsed["coordinates"]),
        "engine": "+".join(engines) if engines else None,
        "raw_lines": texts,
        "raw_text": " | ".join(texts)[:800],
    }
