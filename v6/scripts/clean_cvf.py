"""cvf train 에서 기존 평가 세트(legacy val/test, OI val/test)와 겹치는 사진을 그룹째 뺀 학습 목록을 만든다.

- pHash 해밍거리 <= 8 이면 겹침으로 본다(검사보다 느슨하게).
- 같은 Roboflow 원본(파일명 '.rf.' 앞부분)에서 나온 사진 중 하나라도 겹치면 그 그룹 전체를 뺀다.
- 결과: datasets/cvf15/train_clean.txt, metadata/clean_cvf.json
한계: 4장 이어 붙인(mosaic) 증강본 안에 평가 사진 조각이 들어간 경우는 pHash 로 못 잡는다.
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from leak_check import hashes, popcount64

R = Path("C:/fridge_project/v6")


def main():
    tr, tf = hashes(sorted(glob.glob(str(R / "datasets/cvf15/images/train/*"))))
    ev_files = (glob.glob("C:/fridge_project/v2/datasets/fridge15/images/val/*")
                + glob.glob("C:/fridge_project/v2/datasets/fridge15/images/test/*")
                + glob.glob("C:/fridge_project/v5/datasets/oi13/images/val/*")
                + glob.glob("C:/fridge_project/v5/datasets/oi13/images/test/*"))
    ev, _ = hashes(sorted(ev_files))
    bad = np.zeros(len(tr), bool)
    for i in range(len(ev)):
        bad |= popcount64(tr ^ ev[i]) <= 8
    grp = lambda p: re.split(r"_(jpg|jpeg|png|JPG|JPEG|PNG)\.rf\.", Path(p).name)[0]
    bad_groups = {grp(f) for f, b in zip(tf, bad) if b}
    keep = [f.replace(chr(92), "/") for f in tf if grp(f) not in bad_groups]
    (R / "datasets/cvf15/train_clean.txt").write_text("\n".join(keep) + "\n")
    info = {"train_images": len(tf), "direct_hits": int(bad.sum()), "dropped_groups": len(bad_groups),
            "kept": len(keep), "dropped": len(tf) - len(keep)}
    (R / "metadata/clean_cvf.json").write_text(json.dumps(info, indent=2))
    print("CLEAN", info)


if __name__ == "__main__":
    main()
