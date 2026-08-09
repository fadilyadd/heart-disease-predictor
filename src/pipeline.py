"""
src/pipeline.py — Heart Disease Prediction Pipeline
"""
from .loader import load_data, clean_data, get_stats
from .models import HeartDiseaseClassifier


class HeartDiseasePipeline:
    def __init__(self):
        self.classifier = HeartDiseaseClassifier()

    def run(self) -> dict:
        df = load_data()
        df = clean_data(df)
        stats = get_stats(df)

        print(f"\n{'─' * 50}")
        print("  Training heart disease classifiers...")
        print(f"{'─' * 50}")

        best_f1, best_model, best_result = 0, None, None
        for name in ["random_forest", "lightgbm", "xgboost"]:
            r = self.classifier.train(df, model_name=name)
            print(f"  {name:<22} Acc={r['accuracy']:.1%} "
                  f"F1={r['f1_macro']:.1%} AUC={r['roc_auc']:.3f}")
            if r["f1_macro"] > best_f1:
                best_f1, best_model, best_result = r["f1_macro"], name, r

        print(f"{'─' * 50}")
        print(f"  Best: {best_model} (F1={best_f1:.1%})")
        self.classifier.train(df, model_name=best_model)

        return {"n_patients": stats["n_patients"], "best_model": best_model,
                 "best_result": best_result, "stats": stats}
