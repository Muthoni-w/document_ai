"""Accuracy metrics.

cer / wer   edit distance on the whole page (whitespace collapsed), so reading-order
            mistakes count as errors - this is what a downstream text consumer sees.
word_f1     bag-of-words overlap, order ignored: separates "misread" from "mis-ordered".
field_acc   share of key values (amounts, IDs, dates, names...) found verbatim in the
            output - what an extraction or redaction step actually depends on.
"""
from __future__ import annotations

import re
from collections import Counter

from rapidfuzz.distance import Levenshtein

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", text).strip()


def cer(pred: str, gt: str) -> float:
    p, g = normalize(pred), normalize(gt)
    return Levenshtein.distance(p, g) / max(len(g), 1)


def wer(pred: str, gt: str) -> float:
    p, g = normalize(pred).split(), normalize(gt).split()
    return Levenshtein.distance(p, g) / max(len(g), 1)


def word_f1(pred: str, gt: str) -> float:
    p, g = Counter(normalize(pred).split()), Counter(normalize(gt).split())
    tp = sum((p & g).values())
    if tp == 0:
        return 0.0
    precision, recall = tp / sum(p.values()), tp / sum(g.values())
    return 2 * precision * recall / (precision + recall)


def field_hits(pred: str, fields: dict[str, str]) -> dict[str, bool]:
    p = normalize(pred)
    return {k: normalize(v) in p for k, v in fields.items()}


# Group field names into categories so errors can be attributed (e.g. amounts vs names).
def field_category(name: str) -> str:
    if name.startswith("line_amount") or name in {"amount", "subtotal", "vat", "total"}:
        return "amount"
    if "date" in name or name == "date_of_birth":
        return "date"
    if name in {"phone", "kin_phone", "email"}:
        return "contact"
    if name in {"reference", "invoice_no", "account", "id_number", "policy_number"}:
        return "id"
    return "name/text"


def score(pred: str, gt_lines: list[str], fields: dict[str, str]) -> dict:
    gt = "\n".join(gt_lines)
    hits = field_hits(pred, fields)
    return {
        "cer": cer(pred, gt),
        "wer": wer(pred, gt),
        "word_f1": word_f1(pred, gt),
        "field_acc": sum(hits.values()) / max(len(hits), 1),
        "fields_missed": [k for k, ok in hits.items() if not ok],
        "field_hits": hits,
    }
