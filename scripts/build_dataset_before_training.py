import os
import re
import shutil
import random
from pathlib import Path
from collections import defaultdict

# ========= CONFIG =========
SOURCE_DIR = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\Emotion_recognition\runs\dataset_images"
DEST_ROOT  = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\Emotion_recognition\data\motion_encoding_dataset"

# Split
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10

# Reproductible
SEED = 42

# Déplacer ou copier
MOVE_FILES = True  # False = copie (plus sûr)

# Extensions acceptées
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Nom de dossiers par émotion (codes dans le filename -> dossier)
CODE_TO_DIR = {
    "NEU": "neutral",
    "HAP": "happy",
    "SAD": "sad",
    "ANG": "angry",
    "FEA": "fear",
    "DIS": "disgust",
}

# Regex pour extraire le code émotion (ex: 1001_WSI_HAP_XX.png)
# On cherche un token de 3 lettres parmi ceux du mapping
EMO_REGEX = re.compile(r"(?:^|_)(NEU|HAP|SAD|ANG|FEA|DIS)(?:_|\.|$)", re.IGNORECASE)
# ==========================


def ensure_dirs(dest_root: Path):
    for split in ["train", "val", "test"]:
        for emo_dir in CODE_TO_DIR.values():
            (dest_root / split / emo_dir).mkdir(parents=True, exist_ok=True)


def get_emotion_code(filename: str):
    m = EMO_REGEX.search(filename)
    if not m:
        return None
    return m.group(1).upper()


def split_list(items, train_ratio, val_ratio, test_ratio, rng):
    n = len(items)
    rng.shuffle(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    # le reste en test (évite les erreurs d'arrondi)
    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]
    return train_items, val_items, test_items


def main():
    source = Path(SOURCE_DIR)
    dest_root = Path(DEST_ROOT)

    if not source.exists():
        raise FileNotFoundError(f"SOURCE_DIR introuvable: {source}")
    dest_root.mkdir(parents=True, exist_ok=True)

    ensure_dirs(dest_root)

    # 1) Collecte + groupement par émotion
    files_by_emo = defaultdict(list)
    skipped = []

    for p in source.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            continue

        code = get_emotion_code(p.name)
        if code is None or code not in CODE_TO_DIR:
            skipped.append(p)
            continue

        files_by_emo[code].append(p)

    # 2) Split par classe (stratifié par émotion)
    rng = random.Random(SEED)

    plan = []  # (src_path, split, emo_dir)
    for code, paths in files_by_emo.items():
        paths = list(paths)
        train_items, val_items, test_items = split_list(
            paths, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, rng
        )
        emo_dir = CODE_TO_DIR[code]

        for x in train_items:
            plan.append((x, "train", emo_dir))
        for x in val_items:
            plan.append((x, "val", emo_dir))
        for x in test_items:
            plan.append((x, "test", emo_dir))

    # 3) Déplacement / copie
    moved = 0
    for src_path, split, emo_dir in plan:
        dst_path = dest_root / split / emo_dir / src_path.name

        # évite d’écraser si doublon de noms
        if dst_path.exists():
            stem = dst_path.stem
            suffix = dst_path.suffix
            i = 1
            while True:
                candidate = dst_path.with_name(f"{stem}__dup{i}{suffix}")
                if not candidate.exists():
                    dst_path = candidate
                    break
                i += 1

        if MOVE_FILES:
            shutil.move(str(src_path), str(dst_path))
        else:
            shutil.copy2(str(src_path), str(dst_path))

        moved += 1

    # 4) Résumé
    print("=== TERMINÉ ===")
    total_found = sum(len(v) for v in files_by_emo.values())
    print(f"Images trouvées (avec label reconnu): {total_found}")
    print(f"Images déplacées/copied: {moved}")
    print(f"Images ignorées (label absent/inconnu): {len(skipped)}")

    # Stats par split/émotion
    stats = defaultdict(int)
    for _, split, emo_dir in plan:
        stats[(split, emo_dir)] += 1

    for split in ["train", "val", "test"]:
        print(f"\n[{split}]")
        for emo_dir in CODE_TO_DIR.values():
            print(f"  {emo_dir:8s}: {stats[(split, emo_dir)]}")

    if skipped:
        print("\nExemples ignorés (10 max):")
        for p in skipped[:10]:
            print("  -", p.name)


if __name__ == "__main__":
    main()
