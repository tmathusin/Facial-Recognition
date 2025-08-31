import cv2, glob, os
from pathlib import Path

src_dir = "data/att_faces"
count = 0
for pgm_path in glob.glob(f"{src_dir}/**/*.pgm", recursive=True):
    img = cv2.imread(pgm_path, cv2.IMREAD_UNCHANGED)
    out_path = Path(pgm_path).with_suffix('.png')
    cv2.imwrite(str(out_path), img)
    os.remove(pgm_path)
    count += 1
print(f"Converted {count} .pgm files to .png")