"""The promotion gate. Roadmap Chunk 9.2 task 6.

The rule is the roadmap's own: a new model replaces the current one only if it
improves ROC-AUC on the family-disjoint test set **without** increasing the
false-positive rate on the hard-benign set. Both halves have to hold, and the
interesting cases are the ones where exactly one does -- a model that trades
false positives for AUC is precisely what the second half exists to stop.

These tests exercise `decide()` on constructed metrics rather than measuring real
models, because what needs pinning is the decision logic. Measuring is
`training/evaluation/robustness.py`'s job and is tested there.
"""

from __future__ import annotations

from scripts.promote_model import GateMetrics, decide


def _metrics(auc: float, fpr: float, files: int = 39, rows: int = 3049) -> GateMetrics:
    return GateMetrics(
        family_disjoint_auc=auc,
        hard_benign_fpr=fpr,
        hard_benign_files=files,
        family_disjoint_test_rows=rows,
        measured_at="2026-10-07T00:00:00+00:00",
    )


INCUMBENT = _metrics(0.9626, 0.0)


def test_better_auc_and_equal_fpr_promotes():
    decision = decide(INCUMBENT, _metrics(0.9700, 0.0))
    assert decision.promote is True
    assert decision.auc_improved and decision.fpr_held


def test_better_auc_and_lower_fpr_promotes():
    decision = decide(_metrics(0.9626, 0.05), _metrics(0.9700, 0.02))
    assert decision.promote is True


def test_better_auc_but_worse_fpr_is_rejected():
    """The case the second half of the rule exists for: a model that detects more
    by flagging more real installers has not improved."""
    decision = decide(INCUMBENT, _metrics(0.9900, 0.03))
    assert decision.promote is False
    assert decision.auc_improved is True
    assert decision.fpr_held is False
    assert any("ROSE" in reason for reason in decision.reasons)


def test_lower_fpr_but_no_auc_gain_is_rejected():
    """Symmetric: a quieter model that detects no better is not an upgrade."""
    decision = decide(_metrics(0.9626, 0.05), _metrics(0.9626, 0.0))
    assert decision.promote is False
    assert decision.fpr_held is True
    assert decision.auc_improved is False


def test_a_tie_keeps_the_incumbent():
    """Equal AUC is not an improvement, and the shipped model has the advantage of
    already being tested and documented."""
    decision = decide(INCUMBENT, _metrics(0.9626, 0.0))
    assert decision.promote is False
    assert any("tie" in reason for reason in decision.reasons)


def test_floating_point_noise_does_not_count_as_improvement():
    decision = decide(INCUMBENT, _metrics(0.9626 + 1e-9, 0.0))
    assert decision.promote is False


def test_a_clear_regression_is_rejected_on_both_counts():
    decision = decide(INCUMBENT, _metrics(0.9000, 0.10))
    assert decision.promote is False
    assert not decision.auc_improved
    assert not decision.fpr_held


def test_deltas_are_reported_for_the_record():
    decision = decide(INCUMBENT, _metrics(0.9700, 0.02))
    assert decision.auc_delta > 0
    assert decision.fpr_delta > 0


def test_a_smaller_benign_corpus_is_called_out_as_not_like_for_like():
    """39 files means one extra flagged file is 2.6 percentage points. Comparing
    an FPR measured over fewer files to one measured over more is not a
    comparison, and the report has to say so."""
    decision = decide(INCUMBENT, _metrics(0.9700, 0.0, files=5))
    assert any("not like-for-like" in reason for reason in decision.reasons)


def test_every_decision_explains_both_halves_of_the_rule():
    """Whatever the verdict, a reader must be able to see what each half did."""
    for candidate in (_metrics(0.97, 0.0), _metrics(0.95, 0.1), _metrics(0.9626, 0.0)):
        reasons = " ".join(decide(INCUMBENT, candidate).reasons)
        assert "ROC-AUC" in reasons
        assert "false-positive rate" in reasons
