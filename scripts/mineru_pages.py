"""Run in the dedicated MinerU 4 environment. Cache by source digest."""
import hashlib
import html
import json
import re
import sys
from pathlib import Path


def main(root: Path, cache: Path):
    import mineru
    from opencc import OpenCC

    simplified = OpenCC("t2s")
    cache.mkdir(parents=True, exist_ok=True)
    for entry in json.loads((root / "sources.json").read_text(encoding="utf-8")):
        path = root / entry["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"PDF checksum mismatch: {path}")
        ocr = entry.get("ocr", False)
        target = cache / (digest + (".ocr.json" if ocr else ".json"))
        if target.exists():
            continue
        result = mineru.parse(path, tier="basic" if ocr else "flash", ocr_mode="ocr" if ocr else "txt", image_analysis=False)
        pages = []
        for page in result.pages:
            single = result.middle_json.model_copy(update={"pages": [page]})
            text = mineru.ParseResult(single).markdown()
            text = re.sub(r"!\[[^\]]*]\([^)]*\)", "", text)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\[([^]]+)]\([^)]*\)", r"\1", text)
            text = simplified.convert(html.unescape(text))
            text = re.sub(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])", "", text)
            text = re.sub(r"\n{2,}", "\n", text).strip()
            pages.append(text)
        count = len(re.findall(r"[\u4e00-\u9fff]", "".join(pages)))
        print(path.name, len(pages), count, flush=True)
        if count < 80:
            raise ValueError(f"Missing Chinese text: {path}. Use OCR before importing.")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
