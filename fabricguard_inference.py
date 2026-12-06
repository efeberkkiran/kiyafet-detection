"""Kusur modeli için ortak tahmin yardımcıları (uygulama ve ölçüm betikleri kullanır).

Parçalı tarama: Büyük bir fotoğraf modele verilmeden önce eğitim boyutuna
küçültülür; bu sırada küçük lekeler birkaç piksele iner ve kaybolabilir.
Parçalı taramada fotoğraf, birbirine biraz binen parçalara bölünür; her parça ve
fotoğrafın tamamı ayrı ayrı taranır, kutular fotoğraf koordinatlarına taşınıp
sınıf bazında çakışanlar (NMS) elenir.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from ultralytics.engine.results import Results


def tile_boxes(width: int, height: int, grid: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """grid x grid parçanın (x0, y0, x1, y1) kutularını verir; parçalar `overlap` kadar biner."""
    tile_w = width / (grid - (grid - 1) * overlap)
    tile_h = height / (grid - (grid - 1) * overlap)
    step_w, step_h = tile_w * (1 - overlap), tile_h * (1 - overlap)
    tiles = []
    for row in range(grid):
        for col in range(grid):
            x0, y0 = int(col * step_w), int(row * step_h)
            tiles.append((x0, y0, min(width, int(x0 + tile_w)), min(height, int(y0 + tile_h))))
    return tiles


def predict(model, image: Image.Image, conf, imgsz: int, device, classes=None,
            grid: int = 1, iou: float = 0.5) -> Results:
    """Tek fotoğraf için tahmin yapar.

    conf: tek sayı ya da {sınıf_no: eşik} sözlüğü (sınıfa özel güven eşiği).
    grid: 1 ise normal tahmin; 2 veya 3 ise parçalı tarama.
    """
    thresholds = conf if isinstance(conf, dict) else None
    base_conf = min(thresholds.values()) if thresholds else conf

    crops = [(0, 0, image.width, image.height)]
    if grid > 1:
        crops += tile_boxes(image.width, image.height, grid)

    found = []
    for x0, y0, x1, y1 in crops:
        part = image if (x0, y0, x1, y1) == crops[0] else image.crop((x0, y0, x1, y1))
        result = model.predict(part, conf=base_conf, imgsz=imgsz, device=device,
                               classes=classes, verbose=False)[0]
        data = result.boxes.data.clone().cpu()  # x0, y0, x1, y1, conf, cls
        if len(data):
            data[:, [0, 2]] += x0
            data[:, [1, 3]] += y0
            found.append(data)

    data = torch.cat(found) if found else torch.zeros((0, 6))
    if len(crops) > 1 and len(data):
        keep = batched_nms(data[:, :4], data[:, 4], data[:, 5].long(), iou)
        data = data[keep]
    if thresholds and len(data):
        limits = torch.tensor([thresholds.get(int(c), base_conf) for c in data[:, 5].tolist()])
        data = data[data[:, 4] >= limits]
    data = data[data[:, 4].argsort(descending=True)]

    rgb = np.asarray(image.convert("RGB"))
    return Results(orig_img=rgb[:, :, ::-1].copy(), path="", names=model.names, boxes=data)
