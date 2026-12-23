# -*- coding: utf-8 -*-
"""AI 结果与人工修正结果的差异比较。

按交并比贪心匹配：交并比达到阈值且类别相同视为同一个目标，坐标差超过
容差记为 modify，类别不同记为 relabel；未匹配的 AI 框记为 delete，
未匹配的人工框记为 add。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

IOU_MIN = 0.5
PIX_TOL = 2.0


@dataclass
class Shape:
    label: str
    points: List[List[float]]

    @property
    def rect(self) -> Tuple[float, float, float, float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass
class Op:
    kind: str                      # delete / add / modify / relabel
    index: int
    before: Optional[str] = None
    after: Optional[str] = None


def iou(a: Shape, b: Shape) -> float:
    ax1, ay1, ax2, ay2 = a.rect
    bx1, by1, bx2, by2 = b.rect
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _max_dist(a: Shape, b: Shape) -> float:
    return max(abs(p - q) for p, q in zip(a.rect, b.rect))


def compare(ai_shapes: Sequence[Shape], final_shapes: Sequence[Shape],
            iou_min: float = IOU_MIN, tol: float = PIX_TOL) -> List[Op]:
    ops: List[Op] = []
    used = set()
    for i, a in enumerate(ai_shapes):
        best_j, best_v = None, 0.0
        for j, f in enumerate(final_shapes):
            if j in used:
                continue
            v = iou(a, f)
            if v > best_v:
                best_j, best_v = j, v
        if best_j is None or best_v < iou_min:
            ops.append(Op('delete', i, before=a.label))
            continue
        used.add(best_j)
        f = final_shapes[best_j]
        if a.label != f.label:
            ops.append(Op('relabel', i, before=a.label, after=f.label))
        elif _max_dist(a, f) > tol:
            ops.append(Op('modify', i, before=_fmt(a), after=_fmt(f)))
    for j, f in enumerate(final_shapes):
        if j not in used:
            ops.append(Op('add', j, after=f.label))
    return ops


def _fmt(s: Shape) -> str:
    return ','.join('%d' % round(v) for v in s.rect)


def summarize(ops: Sequence[Op]) -> dict:
    out = {'delete': 0, 'add': 0, 'modify': 0, 'relabel': 0}
    for op in ops:
        out[op.kind] = out.get(op.kind, 0) + 1
    return out