import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


# ── STEP 1: Load the processed data ───────────────────────────────────────────
# We load the cleaned file created by preprocessing.py — not the raw survey.

def load_processed(filepath):
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


# ── STEP 2: Separate features from target ─────────────────────────────────────
# X = everything the model uses to make a prediction (the input)
# y = what we want to predict (the answer)
#
# Think of it like a student: X is the exam question, y is the correct answer.
# During training, the model sees both. During testing, it only sees X.

def split_X_y(df):
    X = df.drop(columns=["got_offer"])
    y = df["got_offer"]
    return X, y


# ── STEP 3: Split into training and test sets ─────────────────────────────────
# We hide 20% of the data from the model during training.
# After training, we test on those hidden rows to see if the model truly learned.
#
# stratify=y → makes sure both sets have the same ratio of 0s and 1s.
# This is important because our data is imbalanced (93% employed).
# Without it, the test set might end up with very few "not employed" examples.

def split_train_test(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,      # 20% goes to test set
        random_state=42,    # fixed seed → same split every time you run it
        stratify=y          # keeps class ratio balanced in both sets
    )
    print(f"Training rows: {len(X_train)}")
    print(f"Test rows:     {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ── STEP 4: Train baseline model ──────────────────────────────────────────────
# This is the same model we had before — default settings, no tuning.
# We keep it as a reference point to compare against the tuned version.
#
# class_weight="balanced" → the key fix for our imbalanced data.
# It tells the model: "pay more attention to the rare class (not employed)."

def train_baseline(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    print("Baseline model trained.")
    return model


# ── STEP 5: Hyperparameter tuning with RandomizedSearchCV ─────────────────────
#
# WHAT IS A HYPERPARAMETER?
#   A setting you choose before training — the model can't learn it from data.
#   Example: how many trees to build (n_estimators). The model doesn't decide
#   this itself; you pick it. Picking well = better model.
#
# WHY RANDOMIZED SEARCH AND NOT JUST GUESSING?
#   Random Forest has ~5 hyperparameters, each with multiple options.
#   Testing all combinations (5^5 = 3125) takes forever.
#   RandomizedSearchCV picks N random combinations and tests only those.
#   You get most of the benefit in a fraction of the time.
#
# HOW DOES IT EVALUATE EACH COMBINATION — CROSS-VALIDATION (cv=5)?
#   For each combination, it doesn't just train once (that could be lucky).
#   It splits the training data into 5 chunks and runs 5 times:
#
#     Run 1: train on chunks [2,3,4,5] → test on chunk [1]
#     Run 2: train on chunks [1,3,4,5] → test on chunk [2]
#     ...
#     Final score = average of all 5 runs
#
#   This gives a reliable estimate of real performance — not just one lucky split.
#
# WHY SCORING="f1_macro"?
#   Our data is 93% employed / 7% not employed.
#   Accuracy is misleading here — a model that always says "employed" gets 93%.
#   f1_macro averages the F1 score of BOTH classes equally, so the model
#   is forced to perform well on the rare class too, not just the common one.
#
# WHAT EACH HYPERPARAMETER CONTROLS:
#   n_estimators    → how many trees to build. More = more stable but slower.
#   max_depth       → how deep each tree can grow. Deep trees memorize data
#                     (overfit); shallow trees might miss patterns (underfit).
#                     None = unlimited depth.
#   min_samples_split → minimum rows needed to split a node. Higher = simpler
#                     trees, less overfitting.
#   min_samples_leaf  → minimum rows required at a leaf (end node). Higher =
#                     smoother predictions.
#   max_features    → how many features each tree considers at each split.
#                     "sqrt" = square root of total features (classic default).
#                     "log2" = log2 of total features (even fewer, more random).

def tune_hyperparameters(X_train, y_train, n_iter=50):
    # Define the ranges to search over
    param_grid = {
        "n_estimators":     [50, 100, 200, 300, 500],
        "max_depth":        [None, 10, 20, 30, 40],
        "min_samples_split":[2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features":     ["sqrt", "log2"],
    }

    base_model = RandomForestClassifier(
        class_weight="balanced",  # always keep this — it's essential for our imbalance
        random_state=42
    )

    search = RandomizedSearchCV(
        estimator   = base_model,
        param_distributions = param_grid,
        n_iter      = n_iter,   # try 50 random combinations out of all possible ones
        cv          = 5,        # 5-fold cross-validation for each combination
        scoring     = "f1_macro",  # optimize for balanced performance on both classes
        n_jobs      = -1,       # use all CPU cores to run folds in parallel → faster
        random_state= 42,       # reproducible random sampling
        verbose     = 1         # print progress so you can see it's working
    )

    print(f"\nSearching over {n_iter} random combinations (5-fold CV each)...")
    print("This may take a few minutes...\n")
    search.fit(X_train, y_train)

    print(f"\n── Best hyperparameters found ────────────────────────")
    for param, value in search.best_params_.items():
        print(f"  {param:<22} {value}")
    print(f"\n  Best CV f1_macro score: {search.best_score_:.4f}")

    return search.best_estimator_  # the already-trained model with best params


# ── STEP 6: Evaluate and compare ──────────────────────────────────────────────
# Print a classification report with a label so we can compare baseline vs tuned.

def evaluate(model, X_test, y_test, label="Model"):
    predictions = model.predict(X_test)
    print(f"\n── {label} — Evaluation on test set ──")
    print(classification_report(y_test, predictions, target_names=["not employed", "employed"]))


# ── STEP 7: Save the model ────────────────────────────────────────────────────
# We save the trained model to a file so we can load it later in evaluate.py
# without having to retrain from scratch every time.

def save_model(model, filepath):
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")


# ── Run everything ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_processed("data/processed.csv")
    X, y = split_X_y(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    # Train baseline (old model, for comparison)
    baseline = train_baseline(X_train, y_train)
    evaluate(baseline, X_test, y_test, label="Baseline (default params)")

    # Tune and get best model
    best_model = tune_hyperparameters(X_train, y_train, n_iter=50)
    evaluate(best_model, X_test, y_test, label="Tuned model")

    # Save the tuned model (overwrites old one)
    save_model(best_model, "data/model.pkl")
