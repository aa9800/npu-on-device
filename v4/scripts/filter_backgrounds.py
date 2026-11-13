"""생성 배경 중 과채류가 섞여 나온 것을 걸러낸다(라벨 없는 양성 방지).

실행(.venv-fridge): python filter_backgrounds.py <검출기 가중치>
backgrounds_raw → 검출 conf>=0.20 이 하나도 없으면 backgrounds 로 복사, 있으면 backgrounds_rejected.
"""
import json
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

SY = Path("C:/fridge_project/v4/synth")
RAW, OK, NG = SY / "backgrounds_raw", SY / "backgrounds", SY / "backgrounds_rejected"


def main():
    OK.mkdir(exist_ok=True); NG.mkdir(exist_ok=True)
    m = YOLO(sys.argv[1])
    files = sorted(RAW.glob("*.jpg"))
    kept, rej = 0, []
    for i in range(0, len(files), 16):
        chunk = files[i:i + 16]
        for f, r in zip(chunk, m.predict([str(f) for f in chunk], imgsz=640, conf=0.20, device=0, verbose=False)):
            if len(r.boxes) == 0:
                shutil.copy2(f, OK / f.name); kept += 1
            else:
                shutil.copy2(f, NG / f.name)
                rej.append({"file": f.name, "cls": [m.names[int(c)] for c in r.boxes.cls]})
    (SY / "background_filter.json").write_text(json.dumps({"kept": kept, "rejected": rej}, indent=1), encoding="utf-8")
    print("FILTER_DONE kept", kept, "rejected", len(rej), flush=True)


if __name__ == "__main__":
    main()
