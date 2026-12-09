from pathlib import Path
from typing import Dict, List, Tuple
import hashlib
import yaml
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def load_dataset_registry(registry_path: Path) -> Dict[str, dict]:
    with open(registry_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("datasets", {})


def validate_dataset_license(
    registry: Dict[str, dict],
    dataset_name: str,
    require_commercial: bool = False,
) -> dict:
    if dataset_name not in registry:
        raise ValueError(f"Dataset '{dataset_name}' is not registered in registry.yaml")
    entry = registry[dataset_name]
    if require_commercial and not entry.get("commercial_allowed", False):
        raise PermissionError(
            f"Dataset '{dataset_name}' ({entry.get('license_name')}) is not licensed for commercial training."
        )
    raw_path = Path(entry["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {raw_path}")
    return entry


def identity_based_split(
    items: List[str],
    identities: List[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Split indices by identity so the same person never appears in both train and val/test."""
    if len(items) != len(identities):
        raise ValueError("items and identities must have equal length")

    unique_ids = set(identities)
    indices = list(range(len(items)))

    if len(unique_ids) == len(items):
        train_idx, temp_idx = train_test_split(
            indices, test_size=val_ratio + test_ratio, random_state=seed
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        val_idx, test_idx = train_test_split(temp_idx, test_size=rel_test, random_state=seed)
        return train_idx, val_idx, test_idx

    gss1 = GroupShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, temp_idx = next(gss1.split(indices, groups=identities))

    temp_groups = [identities[i] for i in temp_idx]
    rel_test = test_ratio / (val_ratio + test_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    val_rel, test_rel = next(gss2.split(temp_idx, groups=temp_groups))

    return list(train_idx), [temp_idx[i] for i in val_rel], [temp_idx[i] for i in test_rel]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

