"""Download the two networks that find people and their joints into models/ (about 280 MB).

    python -m replay4d.get_models

Both come from OpenMMLab under Apache-2.0; see CREDITS.md. They are only needed to rebuild a play from footage.
"""
import subprocess
import zipfile
from replay4d.people import MODELS

BASE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
FILES = {"yolox_m.onnx": "yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
         "rtmpose-x.onnx": "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"}


def main():
    MODELS.mkdir(exist_ok=True)
    for name, archive in FILES.items():
        if (MODELS / name).exists():
            print(f"{name}: already here")
            continue
        print(f"{name}: downloading {archive}", flush=True)
        packed = MODELS / (archive + ".part")
        # curl, because Python on a Mac often has no certificates to check the server with
        if subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(packed), BASE + archive]).returncode:
            raise SystemExit(f"could not download {BASE + archive}")
        z = zipfile.ZipFile(packed)
        inner = next(n for n in z.namelist() if n.endswith("end2end.onnx"))
        part = MODELS / (name + ".part")
        part.write_bytes(z.read(inner))
        part.rename(MODELS / name)               # so a broken download never looks finished
        z.close()
        packed.unlink()


if __name__ == "__main__":
    main()
