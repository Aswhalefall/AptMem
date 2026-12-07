"""Bundle the project page data for standalone viewing."""

import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "docs/data/evidence.json").read_text())
    (root / "docs/evidence-data.js").write_text(
        "window.APTMEM_EVIDENCE = " + json.dumps(data, ensure_ascii=False) + ";\n"
    )


if __name__ == "__main__":
    main()
