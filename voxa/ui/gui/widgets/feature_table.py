"""The full 23-feature table. Roadmap Chunk 7.2 task 5.

Rows are always in frozen `FEATURE_NAMES` order, never in dictionary-iteration
order: the order *is* the contract (SP-1), and an analyst comparing this table
against a PE viewer needs the index column to mean what the feature spec says it
means.

Sentinel values are labelled rather than shown raw. `-1.0` for the entropy
fields is the documented "this PE has no sections" marker, and a table showing
"-1.0000" bits of entropy would be read as a measurement, which it is not.

Features the model ignored are labelled too, for the same reason (ADR 0004). A
feature that was constant across the training split is replaced with the training
constant before either model sees the row, so its real value -- which this table shows,
because an analyst inspecting a PE wants it -- had no influence whatsoever on the
verdict beside it. Showing `image_base = 5368709120` next to a confidence score without
saying so implies the one informed the other.
"""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem

from voxa.core.features.spec import FEATURE_NAMES

# Documented in docs/feature_spec.md for mean_section_entropy and
# max_section_entropy: "Sentinel -1.0 if the PE has zero sections".
ENTROPY_SENTINEL = -1.0
SENTINEL_FEATURES = ("mean_section_entropy", "max_section_entropy")


#: Shown in the "Used by model" column. Spelled out rather than a bare "no" so the
#: column is readable without the tooltip or the ADR.
USED_LABEL = "yes"
UNUSED_LABEL = "no — constant in training"
UNUSED_TOOLTIP = (
    "This feature was constant across the training split, so it is replaced with the "
    "training constant before either model runs. The value shown is the real value "
    "read from this file, but it did not affect the verdict. See "
    "docs/adr/0004-constant-feature-neutralisation.md."
)


def format_feature_value(name: str, value: float) -> str:
    if name in SENTINEL_FEATURES and value == ENTROPY_SENTINEL:
        return "n/a (no sections)"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.4f}"


class FeatureTable(QTableWidget):
    def __init__(self, parent=None):
        super().__init__(0, 4, parent)
        self.setHorizontalHeaderLabels(["#", "Feature", "Value", "Used by model"])
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setAlternatingRowColors(True)
        header = self.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        # Tall enough to show a useful slice without pushing the primary result
        # off the fold; the section it lives in starts collapsed anyway.
        self.setMaximumHeight(260)

    def set_features(self, features: dict[str, float], unused: Sequence[str] = ()) -> None:
        """`unused` names the features the loaded bundle ignored -- normally
        `voxa.core.inference.engine.unused_feature_names()`. It defaults to empty so a
        caller without a loaded bundle still renders the table, just without the
        marking, rather than failing or forcing a model load to draw a column.
        """
        if not features:
            self.setRowCount(0)
            return
        ignored = set(unused)

        self.setRowCount(len(FEATURE_NAMES))
        for row, name in enumerate(FEATURE_NAMES):
            value = features[name]

            index_item = QTableWidgetItem(str(row))
            index_item.setForeground(Qt.GlobalColor.gray)
            index_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.setItem(row, 0, index_item)

            self.setItem(row, 1, QTableWidgetItem(name))

            value_item = QTableWidgetItem(format_feature_value(name, value))
            value_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if name in SENTINEL_FEATURES and value == ENTROPY_SENTINEL:
                value_item.setToolTip(
                    "The documented sentinel for a PE with no sections, not a measured value."
                )
            self.setItem(row, 2, value_item)

            is_unused = name in ignored
            used_item = QTableWidgetItem(UNUSED_LABEL if is_unused else USED_LABEL)
            used_item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            if is_unused:
                used_item.setToolTip(UNUSED_TOOLTIP)
                # Grey the whole row: the value is real, but it is not evidence.
                for column in (1, 2, 3):
                    item = self.item(row, column)
                    if item is not None:
                        item.setForeground(Qt.GlobalColor.gray)
            self.setItem(row, 3, used_item)

    def clear_features(self) -> None:
        self.setRowCount(0)


__all__ = [
    "ENTROPY_SENTINEL",
    "SENTINEL_FEATURES",
    "UNUSED_LABEL",
    "UNUSED_TOOLTIP",
    "USED_LABEL",
    "FeatureTable",
    "format_feature_value",
]
