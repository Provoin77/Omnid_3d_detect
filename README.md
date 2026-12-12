# Omnid_3d_detect

Проект определяет занятость уличной парковки по видео с бортовой камеры трамвая. Cube R-CNN оценивает 3D-положение автомобилей, после чего проект синхронизирует кадры с GPS, переносит наблюдения на карту и проверяет их попадание в размеченные парковочные полигоны. Промежуточные результаты сохраняются в JSON, итоговая карта — в HTML.

## Режимы обработки

| Режим | Обработка видео | Построение карты | Карта |
| --- | --- | --- | --- |
| Многокадровый с трекингом | `main_pipeline.py` | `build_map.py` | `final_parking_map.html` |
| Покадровый | `main_pipeline2.py` | `build_map2.py` | `final_parking_map_single_frame.html` |
| Гибридный | `main_pipeline3.py` | `build_map3.py` | `final_parking_map_hybrid.html` |

Гибридный режим сопоставляет кластеры покадровых наблюдений с трекингом. В покадровом режиме радиус кластеризации в `build_map2.py` составляет 2,5 м. Каждый скрипт `main_pipeline*.py` по умолчанию строит соответствующую карту после обработки. Скрипты построения карт можно запускать отдельно по сохранённому JSON. Карты и метрики сохраняются в `outputs/`.

## Подготовка данных и среды

```bash
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/omni3d.git external/omni3d_repo
```

Установите PyTorch, Detectron2 и PyTorch3D согласно инструкциям Omni3D. Скачайте веса `DLA34` из колонки `Omni3D (Outdoor only)` и сохраните их как `models/cubercnn_outdoor.pth`. [Инструкции Omni3D](https://github.com/facebookresearch/omni3d#installation) · [Cube R-CNN Model Zoo](https://github.com/facebookresearch/omni3d/blob/main/MODEL_ZOO.md).

- `data/raw/` — видео, например `new.003.039.left.avi`.
- `data/telemetry/` — соответствующие файлы `cam*.csv` и `gps*.csv`. По умолчанию номер эпизода извлекается из имени видео и сопоставляется со столбцом `episode` камерной телеметрии.
- `data/map/parking_allowed_zones.geojson` — размеченные участки парковки. Для каждой зоны укажите `properties.name`, `properties.side` (`left` или `right` по ходу движения) и замкнутый `Polygon`. В вершинах сначала идёт долгота, затем широта.
- `data/calib/farImage.yml` — файл калибровки, используемый в исходной конфигурации. Для другой камеры проверьте параметры калибровки и `CALIBRATION_FILE`.

Публичный репозиторий содержит исходный код и калибровочные конфигурации. Видео, сырая телеметрия, рабочие полигоны, результаты прогонов и веса хранятся отдельно.

## Запуск гибридного режима

```bash
python main_pipeline3.py
```

Просмотреть результат можно в `outputs/final_parking_map_hybrid.html`. Если JSON уже сохранён и требуется лишь перестроить карту, запустите `python build_map3.py`.

Для разметки нового участка используйте `parking_zone_draw_tool_debug_v3.py` и HTML-карту с маршрутом. Для быстрой проверки на нескольких кадрах задайте `MAX_FRAMES_PER_VIDEO` в выбранном скрипте обработки.

Чтобы построить карту по трекингу до разметки полигонов, запустите `python build_map_not_polygons.py` с готовым `data/json_db/parking_detections.json` и GPS-телеметрией.

```bash
python parking_zone_draw_tool_debug_v3.py --map outputs/final_parking_map.html --out data/map/parking_allowed_zones.geojson
```
