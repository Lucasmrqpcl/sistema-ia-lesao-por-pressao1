"""Audita duplicatas e conflitos de rótulo no dataset de lesões."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "dataset"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    by_hash = defaultdict(list)
    total = 0
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            digest = sha256(path.read_bytes()).hexdigest()
            parts = path.relative_to(ROOT).parts
            split, class_name = parts[0], parts[1]
            by_hash[digest].append({"path": path, "split": split, "class": class_name})
            total += 1

    duplicate_groups = [items for items in by_hash.values() if len(items) > 1]
    conflicts = [items for items in duplicate_groups if len({item["class"] for item in items}) > 1]
    print(f"total_images={total}")
    print(f"duplicate_groups={len(duplicate_groups)}")
    print(f"conflicting_label_groups={len(conflicts)}")
    for items in conflicts:
        print("\nCONFLICT:")
        for item in items:
            print(f"  {item['split']}/{item['class']}/{item['path'].name}")


if __name__ == "__main__":
    main()
