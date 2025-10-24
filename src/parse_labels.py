import json, re
from pathlib import Path

def load_labels(label_files):
    """라벨 파일을 느슨하게 파싱하여
    반환: dict[str image_name] -> list[ { 'text': str, 'poly': [(x,y)...] } ]
    """
    db = {}
    for lf in label_files:
        t = Path(lf).read_text(encoding='utf-8', errors='ignore')
        if lf.suffix.lower()=='.json':
            try:
                j = json.loads(t)
            except Exception:
                continue
            # 흔한 키 패턴 커버
            items = []
            if isinstance(j, dict):
                anns = j.get('annotations') or j.get('images') or j.get('labels') or []
                for a in anns:
                    if not isinstance(a, dict): 
                        continue
                    txt = a.get('text') or a.get('transcription') or a.get('label') or ""
                    poly = a.get('points') or a.get('polygon') or a.get('poly')
                    box  = a.get('bbox')
                    if box and not poly:
                        x,y,w,h = box
                        poly = [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]
                    if txt and poly:
                        items.append({'text':str(txt), 'poly':[(float(x),float(y)) for x,y in poly]})
                name = j.get('image') or j.get('file_name') or j.get('name') or Path(lf).stem
                if items:
                    db[name] = items
            elif isinstance(j, list):
                for rec in j:
                    if not isinstance(rec, dict): continue
                    name = rec.get('image') or rec.get('file_name') or rec.get('name')
                    poly = rec.get('points') or rec.get('polygon') or rec.get('poly')
                    txt  = rec.get('text') or rec.get('transcription') or rec.get('label')
                    if name and poly and txt:
                        db.setdefault(name, []).append({'text':str(txt), 'poly':[(float(x),float(y)) for x,y in poly]})
        else:
            # TSV/TXT: image \t x1,y1,...,x4,y4 \t text
            for line in t.splitlines():
                parts = line.strip().split('\t')
                if len(parts)>=3:
                    name, coords, txt = parts[0], parts[1], parts[2]
                    nums = [float(v) for v in re.split('[, ]', coords) if v]
                    poly = list(zip(nums[::2], nums[1::2]))[:4]
                    db.setdefault(name, []).append({'text':str(txt), 'poly':poly})
    return db
