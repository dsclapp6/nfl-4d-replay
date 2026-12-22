# Credits and licenses

Everything listed here may be used and redistributed with this MIT-licensed project. No team, league or broadcaster branding is included.

## 3D models in `web/assets/`

The models are only the look. Positions and poses come from the measurements. The staged footage in `web/clips/` and the pictures in `web/pictures/` and `docs/` show the same models. The field and the stands are drawn by this project's own code.

| File | What it is | Source and author | License | Changed |
|---|---|---|---|---|
| `body.json` | Player figure | Base mesh, skeleton, skin weights and body shapes from [MakeHuman](https://github.com/makehumancommunity/makehuman), by the MakeHuman team | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Muscular adult shape, 163 bones merged into 17, padding and shoes shaped, split into uniform parts (`tools/make_body.py`) |
| `helmet.glb` | Helmet | ["Football helmet"](https://poly.pizza/m/dCmNk08B6gs) by Poly by Google | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Recolored and resized on the page |

## Code in `web/vendor/`

[three.js](https://threejs.org) r187, © three.js authors, [MIT](web/vendor/three.LICENSE). Only import paths were changed, and `tools/slim_vendor.py` removed comments and indentation from three of the files.

The typeface is [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), by its project authors, under the SIL Open Font License 1.1, cut down to Latin letters. [web/licenses.txt](web/licenses.txt) has the full license texts.

## Networks, downloaded by `python -m replay4d.get_models`

These are not part of this repo. They are only needed to rebuild a play from its clips on your own computer.

| Network | Job | Source | License |
|---|---|---|---|
| YOLOX-m, HumanArt | Finds people | [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Apache-2.0 |
| RTMPose-x, Halpe-26 | Finds 26 joints per person | [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Apache-2.0 |

The license covers the code and weights. Some public datasets they were trained on have their own terms, so check those before any commercial use.

## Python libraries

[NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD), [OpenCV](https://opencv.org) (Apache-2.0), [ONNX Runtime](https://onnxruntime.ai) (MIT), [Matplotlib](https://matplotlib.org) (its own BSD-style license) and, for drawing the staged footage and the pictures, [Playwright](https://playwright.dev) (Apache-2.0), [Pillow](https://python-pillow.org) (MIT-CMU) and [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) (BSD), which downloads FFmpeg (GPL) and runs it as a separate program.
