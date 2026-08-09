"""
train.py — Retrain heart disease model and save to models/heart_model.pkl
Loads data, trains the best model, logs metrics, persists the classifier.
"""
import sys
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.loader import load_data, clean_data, get_stats
from src.models import HeartDiseaseClassifier


def main():
    print("=" * 52)
    print("  HEART DISEASE MODEL — TRAINING")
    print("=" * 52)

    # Load & clean data
    df = load_data()
    df = clean_data(df)
    stats = get_stats(df)
    print(f"\n[Stats] {stats['n_patients']} patients, "
          f"{stats['n_features']} features, "
          f"disease rate: {stats['has_disease_pct']:.1%}")

    # Train all models and pick the best by F1 macro
    classifier = HeartDiseaseClassifier()
    best_f1, best_model, best_result = 0, None, None

    candidates = ["random_forest", "lightgbm", "xgboost"]
    for name in candidates:
        r = classifier.train(df, model_name=name)
        print(f"  {name:<22} Acc={r['accuracy']:.1%}  "
              f"F1={r['f1_macro']:.1%}  AUC={r['roc_auc']:.3f}")
        if r["f1_macro"] > best_f1:
            best_f1, best_model, best_result = r["f1_macro"], name, r

    print(f"\n[Best] {best_model} — F1={best_f1:.1%} "
          f"Acc={best_result['accuracy']:.1%} AUC={best_result['roc_auc']:.3f}")

    # Retrain best model (classifier holds last trained model)
    classifier.train(df, model_name=best_model)

    # Save model + scaler
    out_path = Path("models/heart_model.pkl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(classifier, f)

    print(f"\n[Done] Model saved to {out_path}")
    print("=" * 52)
    return classifier, best_result


if __name__ == "__main__":
    main()
