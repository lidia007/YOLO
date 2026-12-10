# Детектор дефектов дорожного покрытия

Поиск ям и трещин на фотографиях дороги с помощью двух моделей YOLOv8s
и сохранение результата в JSON.

## Что делает

- находит **ямы** моделью `pothole_best.pt` (YOLOv8s, 1 класс);
- находит **трещины** (продольные, поперечные, сетку) моделью `best.pt`;
- отбрасывает ложные срабатывания в небе, кронах и на капоте;
- рисует найденные дефекты на копии фото;
- сохраняет отчёт JSON: класс, уверенность, координаты рамки;
- по возможности читает дату съёмки и GPS-координаты из EXIF.

## Установка

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Файлы весов `best.pt` и `pothole_best.pt` должны лежать рядом с `main.py`.

## Запуск

```bash
python main.py images.png                  # один файл
python main.py "фото"                      # вся папка
python main.py "фото" --out результат       # своя папка результатов
python main.py "фото" --conf 0.4           # свой порог уверенности
python main.py "фото" --no-cracks          # только ямы
```

Результат: `output_results/detected_<имя>.jpg` и
`output_results/<имя>_report.json`.

## Структура отчёта

```json
{
  "source_image": "road.jpg",
  "annotated_image": "output_results/detected_road.jpg",
  "timestamp": null,
  "coordinates": { "lat": null, "lon": null },
  "defects_found": 2,
  "summary": "На участке дороги выявлено дефектов: 2 (ям: 2).",
  "class_counts": { "pothole": 2 },
  "detections": [
    {
      "class": "pothole",
      "problem_description": "Обнаружена выбоина (яма) на дорожном покрытии",
      "confidence": 0.87,
      "bbox_pixels": [563.8, 712.3, 764.8, 782.2]
    }
  ]
}
```

## Модели

- ямы — https://huggingface.co/peterhdd/pothole-detection-yolov8
- трещины — https://huggingface.co/vinothvikas1987/pothole-detection-yolov8

## Ограничения

- ночные кадры и сильный дождь модель видит хуже;
- тонкие волосяные трещины могут пропускаться;
- ямы крупнее ~5 м в обучающей выборке почти не встречались.
