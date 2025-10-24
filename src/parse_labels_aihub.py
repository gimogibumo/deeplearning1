# -*- coding: utf-8 -*-
import json
from pathlib import Path

def _poly_from_xy_arrays(x_arr, y_arr):
    return [(float(x_arr[i]), float(y_arr[i])) for i in range(min(len(x_arr), len(y_arr)))]

def load_aihub_bbox(json_paths):
    """AI-Hub 대용량 손글씨 OCR (자유필사) JSON 파서
    반환: dict[image_stem] = list[ { 'text': str, 'poly': [(x,y)*4] } ]
    """
    db = {}
    for jp in map(Path, json_paths):
        with jp.open('r', encoding='utf-8', errors='ignore') as f:
            j = json.load(f)
        stem = j.get('Images', {}).get('identifier') or jp.stem
        items = []
        for box in j.get('bbox', []):
            txt = str(box.get('data', '')).strip()
            x_arr = box.get('x', []); y_arr = box.get('y', [])
            if not txt or not x_arr or not y_arr:
                continue
            poly = _poly_from_xy_arrays(x_arr, y_arr)
            if len(poly) >= 4:
                items.append({'text': txt, 'poly': poly[:4]})
        if items:
            db[stem] = items
    return db
