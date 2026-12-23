# image-resize-bilinear

Resampling a 2D array three ways: nearest neighbour, bilinear, and bicubic with the Catmull-Rom kernel. The demo round-trips a real image through each and reports PSNR, which shows the tradeoff instead of asserting it.

## Layout

```
resizelite/resize.py    nearest, bilinear, bicubic, psnr
tests/test_resize.py    8 tests
demo.py                 the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
source image: 64x64, range 0-255

method       2x upscale    4x down then up
nearest           inf dB            16.29 dB
bilinear        29.58 dB            20.11 dB
bicubic         30.83 dB            20.29 dB

detail check on a step edge (values may overshoot 0-255 with bicubic):
  nearest   min    0.00  max  255.00  edge row:    0.0    0.0    0.0    0.0  255.0  255.0  255.0  255.0
  bilinear  min    0.00  max  255.00  edge row:    0.0    0.0   31.9   95.6  159.4  223.1  255.0  255.0
  bicubic   min  -18.68  max  273.68  edge row:  -18.7  -12.2   21.4   88.2  166.8  233.6  267.2  273.7
```

`python -m pytest -q`:

```
........                                                                 [100%]
8 passed in 0.06s
```

## What the numbers say

- 2x upscale against a pixel-repeated original: nearest is identical (infinite PSNR, since repeat is exactly what it does), bilinear 29.58 dB, bicubic 30.83 dB.
- 4x downscale then 4x back up: nearest 16.29 dB, bilinear 20.11 dB, bicubic 20.29 dB. All three lose badly, because downscaling without a prefilter throws information away and no interpolator can recover it.
- On a step edge bicubic overshoots to -18.68 and 273.68, the ringing that keeps edges crisp. Bilinear stays inside 0-255, nearest stays blocky.
- A constant image resizes to the same constant with every method, which the tests check rather than assume.

## Limits

- Grayscale 2D arrays only. Colour needs a decision about the colour space, and alpha needs premultiplied handling.
- No anti-aliasing on downscale. The proper fix is area averaging or a widened kernel when the scale factor is below 1; that is exactly why the round-trip numbers are so low.
- No gamma correction. Resampling in sRGB space is technically wrong and shows up as slightly dark or light edges.
- The bicubic kernel is Catmull-Rom, not the full Mitchell-Netravali family, so the sharpness and ringing tradeoff is fixed rather than tunable.
- Everything is in memory: no tiling, so a very large image needs the whole array at once.
