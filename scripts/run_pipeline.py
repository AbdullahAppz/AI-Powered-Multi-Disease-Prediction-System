"""CLI entrypoint to download datasets, preprocess, train all models, and save artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import ensure_raw_datasets
from src.train_models import run_full_training_pipeline


def main() -> None:
    print("1/3 Verifying & downloading real medical datasets...")
    ensure_raw_datasets()

    print("2/3 Cleaning data, running feature selection, and training 4 models per disease...")
    registry = run_full_training_pipeline()

    print("\n3/3 Training Summary:")
    print("-" * 78)
    for key, info in registry["diseases"].items():
        bm = info["best_model"]
        m = info["best_metrics"]
        stats = info["dataset_stats"]
        print(
            f"[{info['display_name']}] Rows={stats['clean_rows']} "
            f"(Pos={stats['positive_count']}, Neg={stats['negative_count']}) | "
            f"Selected={info['selected_features_count']}/{info['total_features']} features | "
            f"Best={bm} | Acc={m['accuracy']:.2%} | Prec={m['precision']:.2%} | "
            f"Rec={m['recall']:.2%} | F1={m['f1_score']:.2%} | AUC={m['roc_auc']:.4f}"
        )
    print("-" * 78)
    print("Saved best models & registry to models/ successfully.")


if __name__ == "__main__":
    main()
