# -*- coding: utf-8 -*-
"""批量自动标注的写盘与后台任务。

写盘复用与人工标注相同的文件格式：VOC 写同名 XML，YOLO 写 labels 目录下的
同名 txt。批量结果与人工结果在文件层面无法区分，后续工具可直接读取。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from extensions.detector import Detection, DetectorUnavailable, YoloDetector

IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


@dataclass
class BatchOptions:
    folder: str
    class_ids: List[int]
    class_names: List[str]
    conf: float = 0.35
    fmt: str = 'xml'          # xml 或 txt
    overwrite: bool = False
    weights: str = 'weights/current.pt'


@dataclass
class BatchSummary:
    done: int = 0
    skipped: int = 0
    failed: int = 0
    boxes: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.done + self.skipped + self.failed


def list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, n) for n in sorted(os.listdir(folder))
            if n.lower().endswith(IMAGE_EXT)]


def label_path_for(image_path: str, fmt: str) -> str:
    base, _ = os.path.splitext(image_path)
    if fmt == 'txt':
        return os.path.join(os.path.dirname(image_path), 'labels',
                            os.path.basename(base) + '.txt')
    return base + '.xml'


def write_yolo(path: str, dets: Sequence[Detection], names: Sequence[str],
               width: int, height: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = []
    for d in dets:
        if d.label not in names:
            continue
        cid = names.index(d.label)
        cx = (d.xmin + d.xmax) / 2.0 / width
        cy = (d.ymin + d.ymax) / 2.0 / height
        bw = (d.xmax - d.xmin) / width
        bh = (d.ymax - d.ymin) / height
        if bw <= 0 or bh <= 0:
            continue
        lines.append('%d %.6f %.6f %.6f %.6f' % (cid, cx, cy, bw, bh))
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def write_voc(path: str, dets: Sequence[Detection], image_name: str,
              width: int, height: int) -> None:
    from xml.sax.saxutils import escape
    parts = ['<annotation>', '  <folder>images</folder>',
             '  <filename>%s</filename>' % escape(image_name),
             '  <size><width>%d</width><height>%d</height><depth>3</depth></size>'
             % (width, height)]
    for d in dets:
        parts.append('  <object>')
        parts.append('    <name>%s</name>' % escape(d.label))
        parts.append('    <difficult>0</difficult>')
        parts.append('    <bndbox>')
        for tag, val in (('xmin', d.xmin), ('ymin', d.ymin),
                         ('xmax', d.xmax), ('ymax', d.ymax)):
            parts.append('      <%s>%d</%s>' % (tag, round(val), tag))
        parts.append('    </bndbox>')
        parts.append('  </object>')
    parts.append('</annotation>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))


class BatchWorker(QThread):
    """后台批量标注任务。只发信号，不触碰任何控件。"""

    progressed = pyqtSignal(int, int, str)     # 已完成, 总数, 当前文件名
    messaged = pyqtSignal(str)
    finished_with = pyqtSignal(object)         # BatchSummary

    def __init__(self, options: BatchOptions, parent=None):
        super().__init__(parent)
        self.options = options
        self._stop = False
        self.summary = BatchSummary()

    def stop(self):
        self._stop = True

    def run(self):
        opts = self.options
        images = list_images(opts.folder)
        total = len(images)
        try:
            detector = YoloDetector(opts.weights)
        except DetectorUnavailable as exc:
            self.messaged.emit(str(exc))
            self.finished_with.emit(self.summary)
            return
        last_emit = 0.0
        for idx, img in enumerate(images, 1):
            if self._stop:
                self.messaged.emit('任务已被用户中止')
                break
            target = label_path_for(img, opts.fmt)
            if os.path.exists(target) and not opts.overwrite:
                self.summary.skipped += 1
            else:
                try:
                    qimg = QImage(img)
                    if qimg.isNull():
                        raise ValueError('图片无法解码')
                    dets = detector.detect(img, opts.conf, opts.class_ids)
                    if opts.fmt == 'txt':
                        write_yolo(target, dets, opts.class_names,
                                   qimg.width(), qimg.height())
                    else:
                        write_voc(target, dets, os.path.basename(img),
                                  qimg.width(), qimg.height())
                    self.summary.done += 1
                    self.summary.boxes += len(dets)
                except Exception as exc:
                    self.summary.failed += 1
                    self.summary.errors.append('%s: %s' % (os.path.basename(img), exc))
            now = time.time()
            if idx % 10 == 0 or idx == total or now - last_emit > 0.2:
                last_emit = now
                self.progressed.emit(idx, total, os.path.basename(img))
        self.finished_with.emit(self.summary)