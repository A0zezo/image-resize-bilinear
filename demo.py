"""Round-trip an image through three resamplers and measure what each one cost."""
import numpy as np

from resizelite import bicubic, bilinear, nearest, psnr


def test_image(size=64):
    ys, xs = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size))
    image += 255 * np.exp(-(((ys - 20) ** 2 + (xs - 20) ** 2) / (2 * 6 ** 2)))     # a blob
    image += 200 * ((ys > 40) & (ys < 50) & (xs > 8) & (xs < 56))                   # a bright bar
    image += 30 * (xs / size)                                                       # a slow gradient
    return np.clip(image, 0, 255)


original = test_image()
print(f"source image: {original.shape[0]}x{original.shape[1]}, range {original.min():.0f}-{original.max():.0f}")
print()
print(f"{'method':10} {'2x upscale':>12} {'4x down then up':>18}")
for name, method in (("nearest", nearest), ("bilinear", bilinear), ("bicubic", bicubic)):
    upscaled = method(original, 128, 128)
    up_psnr = psnr(np.repeat(np.repeat(original, 2, axis=0), 2, axis=1), upscaled)
    downscaled = method(original, 16, 16)
    restored = method(downscaled, 64, 64)
    round_psnr = psnr(original, restored)
    print(f"{name:10} {up_psnr:10.2f} dB {round_psnr:16.2f} dB")

print()
print("detail check on a step edge (values may overshoot 0-255 with bicubic):")
edge = np.zeros((32, 32))
edge[:, 16:] = 255.0
for name, method in (("nearest", nearest), ("bilinear", bilinear), ("bicubic", bicubic)):
    result = method(edge, 128, 128)
    row = result[64]
    step = row[60:68]
    print(f"  {name:9} min {result.min():7.2f}  max {result.max():7.2f}  edge row: "
          + " ".join(f"{value:6.1f}" for value in step))
