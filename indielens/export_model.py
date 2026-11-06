"""Offline export of the training-partition ALS + Steam Indie-tag inference bundle."""
import argparse
from importlib.metadata import version
from pathlib import Path

from .data import load_steam200k
from .evaluation import split_leave_one_out
from .indie_proxy import load_proxy_states
from .inference import DEFAULT_ARTIFACT_DIR, fingerprint, load_inference, save_inference
from .model import ImplicitALSRecommender


def export_model(data_path: Path, proxy_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; choose a new directory: {output_dir}")
    states = load_proxy_states(proxy_path)
    interactions = load_steam200k(data_path)
    if set(states) != set(interactions["game"]):
        raise ValueError("Proxy must cover the original Steam 200K catalog exactly")
    train_validation, reserved_test = split_leave_one_out(interactions, seed=42)
    del reserved_test
    train, validation = split_leave_one_out(train_validation, seed=43)
    del validation
    print("Fitting ALS once on the existing training partition...", flush=True)
    model = ImplicitALSRecommender(
        factors=64, alpha=10.0, regularization=0.1, iterations=20, random_state=42,
    ).fit(train)
    manifest = save_inference(model, states, output_dir, {
        "interactions": {"filename": data_path.name, "sha256": fingerprint(data_path)},
        "proxy": {"filename": proxy_path.name, "sha256": fingerprint(proxy_path)},
        "train_interactions": len(train),
        "libraries": {name: version(name) for name in ("implicit", "numpy", "scipy", "pandas")},
        "als_threads": 1, "blas_threads": 1,
    })
    # Check that the bundle can be restored; no fitting occurs in the loader.
    restored = load_inference(output_dir)
    for user in (str(model.users[0]), "__unknown_export_check__"):
        original = model.recommend(user, 10)
        actual = [entry["game_id"] for entry in restored.recommend(user, 10, 0)["recommendations"]]
        if actual != original:
            raise ValueError("Exported inference rankings do not match the fitted baseline")
    print(f"Saved and checked inference artifacts: {output_dir}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/steam-200k.csv"))
    parser.add_argument("--proxy", type=Path,
                        default=Path("data/processed/experiment-005-step2/steam-indie-proxy.csv"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()
    try:
        export_model(args.data, args.proxy, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
