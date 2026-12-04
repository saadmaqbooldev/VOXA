import numpy as np

from training.models.baseline import evaluate, train_and_evaluate, tree_split_summary


def _separable_synthetic_data(n_benign: int = 360, n_malicious: int = 40, seed: int = 0):
    """A trivially linearly-separable, deliberately imbalanced 2-class dataset:
    logistic regression and the decision tree have real signal to find (proving
    the training/eval code itself works), and benign is reliably the majority
    class in any reasonably-sized train split, so majority_class's behaviour is
    deterministic rather than a coin flip on which class happened to be
    marginally more frequent after shuffling a near-50/50 set."""
    rng = np.random.default_rng(seed)
    n_features = 23
    X_benign = rng.normal(loc=0.0, scale=1.0, size=(n_benign, n_features))
    X_malicious = rng.normal(loc=3.0, scale=1.0, size=(n_malicious, n_features))
    X = np.vstack([X_benign, X_malicious])
    y = np.array([0] * n_benign + [1] * n_malicious)

    shuffle_idx = rng.permutation(len(X))
    return X[shuffle_idx], y[shuffle_idx]


def test_evaluate_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.9, 0.8])
    metrics = evaluate(y_true, y_pred, y_proba)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["false_negative_rate"] == 0.0
    assert metrics["roc_auc"] == 1.0


def test_evaluate_all_wrong_predictions():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])
    metrics = evaluate(y_true, y_pred, None)
    assert metrics["accuracy"] == 0.0
    assert metrics["false_positive_rate"] == 1.0
    assert metrics["false_negative_rate"] == 1.0
    assert metrics["roc_auc"] is None


def test_evaluate_majority_class_style_all_zero_predictions():
    # Mirrors the real majority_class baseline's shape: never predicts the
    # positive class, so recall and precision are both 0, not undefined/NaN.
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0, 0])
    metrics = evaluate(y_true, y_pred, None)
    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["false_negative_rate"] == 1.0
    assert metrics["false_positive_rate"] == 0.0


def test_baselines_are_ordered_majority_worst_tree_best_on_separable_data():
    X, y = _separable_synthetic_data()
    split = len(X) * 7 // 10
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    results = train_and_evaluate(X_train, y_train, X_test, y_test, seed=42)

    majority_auc = results["majority_class"]["metrics"]["roc_auc"]
    logreg_auc = results["logistic_regression"]["metrics"]["roc_auc"]
    tree_auc = results["decision_tree_depth5"]["metrics"]["roc_auc"]

    assert majority_auc == 0.5
    assert logreg_auc > 0.9  # trivially separable data -- should be near-perfect
    assert tree_auc > 0.9
    assert results["majority_class"]["metrics"]["recall"] == 0.0


def test_train_and_evaluate_is_reproducible_from_seed():
    X, y = _separable_synthetic_data(seed=1)
    split = len(X) * 7 // 10
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    r1 = train_and_evaluate(X_train, y_train, X_test, y_test, seed=7)
    r2 = train_and_evaluate(X_train, y_train, X_test, y_test, seed=7)

    for name in r1:
        assert r1[name]["metrics"]["accuracy"] == r2[name]["metrics"]["accuracy"]
        assert r1[name]["metrics"]["roc_auc"] == r2[name]["metrics"]["roc_auc"]


def test_tree_split_summary_mentions_a_real_feature_name():
    X, y = _separable_synthetic_data()
    split = len(X) * 7 // 10
    results = train_and_evaluate(X[:split], y[:split], X[split:], y[split:], seed=42)

    from voxa.core.features.spec import FEATURE_NAMES

    summary = tree_split_summary(results["decision_tree_depth5"]["model"], FEATURE_NAMES)
    assert any(name in summary for name in FEATURE_NAMES)


def test_evaluate_handles_single_class_test_set_without_roc_auc_error():
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 0])
    y_proba = np.array([0.1, 0.2, 0.05])
    metrics = evaluate(y_true, y_pred, y_proba)
    assert metrics["roc_auc"] is None  # undefined with one class present, not a crash
