# Credits and licenses

Everything listed here may be used and redistributed with this MIT-licensed project. No team, league or broadcaster branding is included.

## 3D models in `web/assets/`

The models are only the look. Positions and poses come from the measurements. The pictures in `demo/` and `docs/` show the same models.

| File | What it is | Source and author | License | Changed |
|---|---|---|---|---|
| `body.json` | Player figure | Base mesh, skeleton, skin weights and body shapes from [MakeHuman](https://github.com/makehumancommunity/makehuman), by the MakeHuman team | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Muscular adult shape, 163 bones merged into 17, padding and shoes shaped, split into uniform parts (`tools/make_body.py`) |
| `helmet.glb` | Helmet | ["Football helmet"](https://poly.pizza/m/dCmNk08B6gs) by Poly by Google | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Recolored and resized on the page |
| `ball.glb` | Ball | ["Football"](https://poly.pizza/m/evER7mMwfhC) by jeremy | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Recolored and resized on the page |
| `stadium.glb` | Stands | ["Football stadium"](https://poly.pizza/m/6TZCkGh76m5) by Poly by Google | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Its grass removed, recolored and resized on the page |

## Code in `web/vendor/`

[three.js](https://threejs.org) r187, © three.js authors, [MIT](web/vendor/three.LICENSE). Only import paths were changed, and `tools/slim_vendor.py` removed comments and indentation from three of the files.

## Website engine in `web/engine/`

These run the project's own Python in the visitor's browser. None of them is changed. [web/licenses.txt](web/licenses.txt) has the full license texts.

| File | What it is | License |
|---|---|---|
| `pyodide*`, `python_stdlib.zip` | [Pyodide](https://github.com/pyodide/pyodide) 314.0.8, Python for the browser | MPL-2.0, and the PSF License for Python |
| `numpy*.whl`, `scipy*.whl` | NumPy 2.4.6 and SciPy 1.18.0 | BSD-3-Clause |
| `opencv*.whl` | OpenCV 4.11 | Apache-2.0 |
| `ort*` | [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.31.1 | MIT |
| `joints.onnx` | RTMPose-s, Halpe-26, from [OpenMMLab](https://github.com/open-mmlab/mmpose) | Apache-2.0 |
| `people.onnx` | YOLOX-nano, from [OpenMMLab](https://github.com/open-mmlab/mmpose) | Apache-2.0 |
| `depth.onnx` | BlazePose by Google, from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo) | Apache-2.0 |

The typefaces are [Big Shoulders](https://github.com/xotypeco/big_shoulders) and [Sofia Sans](https://github.com/lettersoup/Sofia-Sans), by their project authors, under the SIL Open Font License 1.1, cut down to Latin letters.

## Networks, downloaded by `python -m replay4d.get_models`

These larger ones are not part of this repo. They are only needed to rebuild a play from footage on your own computer.

| Network | Job | Source | License |
|---|---|---|---|
| YOLOX-m, HumanArt | Finds people | [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Apache-2.0 |
| RTMPose-x, Halpe-26 | Finds 26 joints per person | [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Apache-2.0 |

The license covers the code and weights. Some public datasets they were trained on have their own terms, so check those before any commercial use.

## Python libraries

[NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD), [OpenCV](https://opencv.org) (Apache-2.0), [ONNX Runtime](https://onnxruntime.ai) (MIT), [Matplotlib](https://matplotlib.org) (its own BSD-style license) and, for recording the demo only, [Pillow](https://python-pillow.org) (MIT-CMU) and [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) (BSD), which downloads FFmpeg (GPL) and runs it as a separate program.
