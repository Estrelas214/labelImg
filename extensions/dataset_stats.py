# -*- coding: utf-8 -*-
"""标注文件聚合统计。

只读扫描数据集目录，解析 Pascal VOC XML 或 YOLO txt，产出九项指标与
类别分布、每图框数分布，供统计面板绘图。
"""
from __future__ import annotations

import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree

IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


@dataclass
class StatsResult:
    image_total: int = 0
    labeled_total: int = 0
    box_total: int = 0
    class_counter: Counter = field(default_factory=Counter)
    per_image: List[int] = field(default_factory=list)
    unparsable: int = 0

    @property
    def coverage(self) -> float:
        return self.labeled_total / self.image_total if self.image_total else 0.0

    @property
    def avg_boxes(self) -> float:
        return self.box_total / self.labeled_total if self.labeled_total else 0.0

    @property
    def max_class_ratio(self) -> float:
        if not self.box_total or not self.class_counter:
            return 0.0
        return max(self.class_counter.values()) / self.box_total

    def bins(self) -> List[Tuple[str, int]]:
        edges = [(0, 4), (5, 9), (10, 14), (15, 19), (20, None)]
        out = []
        for lo, hi in edges:
            label = '%d-%d' % (lo, hi) if hi else '20+'
            n = sum(1 for c in self.per_image if c >= lo and (hi is None or c <= hi))
            out.append((label, n))
        return out


def list_images(root: str) -> List[str]:
    out = []
    for name in sorted(os.listdir(root)):
        if name.lower().endswith(IMAGE_EXT):
            out.append(os.path.join(root, name))
    return out


def _find_label(image_path: str, labels_dir: Optional[str]) -> Optional[str]:
    base = os.path.splitext(os.path.basename(image_path))[0]
    if labels_dir:
        p = os.path.join(labels_dir, base + '.txt')
        if os.path.exists(p):
            return p
    if labels_dir:
        p = os.path.join(labels_dir, base + '.xml')
        if os.path.exists(p):
            return p
    for cand in (os.path.splitext(image_path)[0] + '.xml',
                 os.path.join(os.path.dirname(image_path), 'labels', base + '.txt')):
        if os.path.exists(cand):
            return cand
    return None


def _count_voc(path: str) -> Counter:
    root = ElementTree.parse(path).getroot()
    c = Counter()
    for obj in root.findall('object'):
        name = obj.findtext('name')
        if name:
            c[name.strip()] += 1
    return c


def _count_yolo(path: str, classes: List[str]) -> Counter:
    c = Counter()
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                idx = int(float(parts[0]))
            except ValueError:
                continue
            name = classes[idx] if 0 <= idx < len(classes) else '#%d' % idx
            c[name] += 1
    return c


def load_classes(root: str) -> List[str]:
    for name in ('classes.txt', os.path.join('..', 'classes.txt')):
        p = os.path.join(root, name)
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8') as f:
                return [ln.strip() for ln in f if ln.strip()]
    return []


def scan(root: str, days: Optional[int] = None) -> StatsResult:
    """扫描数据集根目录（约定 images/ 与 labels/ 子目录）。

    days 不为空时只统计最近若干天内修改过的标注文件，用于查看近期进度。
    """
    image_dir = os.path.join(root, 'images')
    labels_dir = os.path.join(root, 'labels')
    if not os.path.isdir(image_dir):
        image_dir, labels_dir = root, None
    images = list_images(image_dir)
    classes = load_classes(root)
    cutoff = time.time() - days * 86400 if days else None
    res = StatsResult(image_total=len(images))
    for img in images:
        lp = _find_label(img, labels_dir)
        if not lp:
            continue
        if cutoff is not None and os.path.getmtime(lp) < cutoff:
            continue
        try:
            counter = _count_voc(lp) if lp.lower().endswith('.xml') else _count_yolo(lp, classes)
        except Exception:
            res.unparsable += 1
            continue
        n = sum(counter.values())
        res.labeled_total += 1
        res.box_total += n
        res.per_image.append(n)
        res.class_counter.update(counter)
    return res


def to_rows(res: StatsResult) -> List[Tuple[str, str]]:
    return [
        ('图片总数', str(res.image_total)),
        ('已标注图片', str(res.labeled_total)),
        ('标注完成率', '%.1f%%' % (res.coverage * 100)),
        ('标注框总数', str(res.box_total)),
        ('平均每图框数', '%.1f' % res.avg_boxes),
        ('类别数', str(len(res.class_counter))),
        ('最大类别占比', '%.1f%%' % (res.max_class_ratio * 100)),
        ('无法解析文件', str(res.unparsable)),
    ]