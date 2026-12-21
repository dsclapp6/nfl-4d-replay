"""Strip comments and indentation from the three.js files in web/vendor/, keeping the license header.

    python tools/slim_vendor.py

Run once after copying in a new three.js release. It cuts the website's first download by about a fifth.
"""
from pathlib import Path

FILES = ["three.core.js", "three.module.js", "GLTFLoader.js"]


def slim(src):
    """Drop whole-line comments and leading tabs. Code is never rewritten, only lines that are pure comment."""
    head = src[:src.index("*/") + 2] if src.lstrip().startswith("/*") else ""
    out, block = [], False
    for line in src[len(head):].split("\n"):
        s = line.strip()
        if block:
            block = "*/" not in s
            rest = "" if block else s.split("*/", 1)[1].strip()
            if rest:
                out.append(rest)
        elif s.startswith("/*") and "*/" not in s:
            block = True
        elif s.startswith("/*") and s.endswith("*/") or s.startswith("//"):
            continue
        elif s:
            out.append(line.lstrip("\t"))
    return head + "\n" + "\n".join(out) + "\n"


assert slim("/* license */\n\t/**\n\t * doc\n\t */\n\tfoo(); // keep\n// gone\n/* a */ b();\n/* c\n*/ d();\n") == \
    "/* license */\nfoo(); // keep\n/* a */ b();\nd();\n"

if __name__ == "__main__":
    for name in FILES:
        f = Path(__file__).parent.parent / "web" / "vendor" / name
        before = f.read_text()
        f.write_text(slim(before))
        print(f"{name}: {len(before) // 1000} kB -> {f.stat().st_size // 1000} kB")
