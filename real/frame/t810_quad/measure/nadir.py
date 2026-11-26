"""Print the grid-mm point under the image centre (used as the camera nadir for parallax)."""
import sys
import numpy as np
import rectify as R
a = np.load(sys.argv[1] + '_params.npy')
p, c, f = a[:10], a[10:12], a[12]
print(*np.round(R.apply(p, c[None], c, f, poly=False)[0], 1), sep=':')
