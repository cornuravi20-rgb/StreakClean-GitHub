import sys
sys.path.insert(0, "src")

import cv2
import numpy as np
from streakclean.synth import add_trails, TrailParams, to_float01, extract_patches

img = cv2.imread("data/raw/clean/my_photo.png", cv2.IMREAD_GRAYSCALE)
patches = extract_patches(to_float01(img))
print("patches:", len(patches))

rng = np.random.default_rng(0)
params = TrailParams(length="long", width="thin", brightness="bright", n_trails=1)
out, mask, used = add_trails(patches[0], rng, types=["solid"], params=params)

cv2.imwrite("outputs/previews/trail.png", (out * 255).astype(np.uint8))
cv2.imwrite("outputs/previews/mask.png", mask * 255)
print("trail types:", used)
