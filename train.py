import argparse
import pandas as pd
import os
from preprocess import build_preprocessor
from model_utils import train_and_evaluate, save_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--target", type=str, default="income_above_limit")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--use-smote", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.data_path)
    y = df[args.target]
    X = df.drop(columns=[args.target])

    preprocessor, _, _ = build_preprocessor(df, args.target)

    best_name, best_model, results = train_and_evaluate(
        X, y, preprocessor, use_smote=args.use_smote
    )

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "model.pkl")
    save_model(best_model["pipeline"], model_path)

    with open(os.path.join(args.output_dir, "performance.txt"), "w") as f:
        f.write(f"Best Model: {best_name}\nF1: {best_model['f1']}\n")
        for name, info in results.items():
            f.write(f"\nModel: {name}\n")
            f.write(f"F1: {info['f1']}\n")
            f.write(info['report'] + "\n")

if __name__ == "__main__":
    main()
