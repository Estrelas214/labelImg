# -*- coding: utf-8 -*-
"""纠错复核对话框：展示当前图片的差异，并把修正记入学习样本。"""
from __future__ import annotations

import json
import os
import time
from typing import List

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout,
                             QHeaderView, QLabel, QMessageBox, QPushButton,
                             QTableWidget, QTableWidgetItem, QTextEdit,
                             QVBoxLayout)

from extensions.diff import compare, summarize

KIND_CN = {'delete': '删除（误检）', 'add': '新增（漏检）',
           'modify': '调整位置', 'relabel': '修改类别'}


def _shapes_from_canvas(window) -> List:
    from extensions.diff import Shape
    out = []
    for s in window.canvas.shapes:
        pts = [[p.x(), p.y()] for p in s.points]
        out.append(Shape(s.label, pts))
    return out


def _shapes_from_file(window) -> List:
    from extensions.diff import Shape
    lf = getattr(window, 'label_file', None)
    if lf is None:
        return []
    out = []
    for s in lf.shapes:
        out.append(Shape(s[0], [[p[0], p[1]] for p in s[1]]))
    return out


class ReviewDialog(QDialog):
    def __init__(self, parent=None, window=None):
        super().__init__(parent)
        self.window = window
        self.ops = []
        self.setWindowTitle('纠错复核')
        self.resize(720, 560)
        self._build()
        self.refresh()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        self.file_label = QLabel('当前图片：-')
        self.file_label.setStyleSheet('font-weight:bold;')
        root.addWidget(self.file_label)

        self.summary_label = QLabel('差异：-')
        self.summary_label.setStyleSheet('color:#444;')
        root.addWidget(self.summary_label)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['操作', '框序号', '修改前', '修改后'])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        root.addWidget(self.table, 1)

        self.hint = QTextEdit()
        self.hint.setReadOnly(True)
        self.hint.setFixedHeight(70)
        self.hint.setPlainText('在画布上修改框后点击“重新比对”；确认无误后点击“记录修正”，'
                               '本次差异会写入 feedback/corrections.json，作为增量学习样本。')
        root.addWidget(self.hint)

        bar = QHBoxLayout()
        again = QPushButton('重新比对')
        again.clicked.connect(self.refresh)
        save = QPushButton('记录修正')
        save.setDefault(True)
        save.clicked.connect(self.record)
        learn = QPushButton('查看学习样本')
        learn.clicked.connect(self.open_feedback)
        close = QPushButton('关闭')
        close.clicked.connect(self.close)
        bar.addStretch(1)
        bar.addWidget(again)
        bar.addWidget(save)
        bar.addWidget(learn)
        bar.addWidget(close)
        root.addLayout(bar)

    def refresh(self):
        w = self.window
        if w is None or not getattr(w, 'file_path', None):
            self.file_label.setText('当前图片：未打开')
            return
        self.file_label.setText('当前图片：%s' % os.path.basename(w.file_path))
        ai = _shapes_from_file(w)
        final = _shapes_from_canvas(w)
        self.ops = compare(ai, final)
        summary = summarize(self.ops)
        self.summary_label.setText('差异：误检 %d，漏检 %d，位置调整 %d，类别修正 %d'
                                   % (summary['delete'], summary['add'],
                                      summary['modify'], summary['relabel']))
        self.table.setRowCount(len(self.ops))
        for i, op in enumerate(self.ops):
            for j, v in enumerate([KIND_CN.get(op.kind, op.kind), str(op.index),
                                   op.before or '-', op.after or '-']):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, item)

    def record(self):
        w = self.window
        if w is None or not getattr(w, 'file_path', None):
            return
        base = os.path.dirname(w.file_path)
        fdir = os.path.join(base, 'feedback')
        os.makedirs(fdir, exist_ok=True)
        path = os.path.join(fdir, 'corrections.json')
        records = []
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    records = json.load(f)
            except Exception:
                records = []
        records.append({
            'version': '1.0',
            'image': os.path.basename(w.file_path),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'ops': [{'type': o.kind, 'index': o.index,
                     'before': o.before, 'after': o.after} for o in self.ops],
        })
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        self.hint.setPlainText('已记录，累计 %d 张图片的修正数据。' % len(records))

    def open_feedback(self):
        w = self.window
        if w is None or not getattr(w, 'file_path', None):
            return
        path = os.path.join(os.path.dirname(w.file_path), 'feedback')
        if not os.path.isdir(path):
            QMessageBox.information(self, '暂无样本', '尚未记录任何修正。')
            return
        QMessageBox.information(self, '学习样本目录', path)