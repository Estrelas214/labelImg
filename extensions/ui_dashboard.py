# -*- coding: utf-8 -*-
"""数据统计与分析面板。"""
from __future__ import annotations

import os

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QDialog,
                             QFileDialog, QGridLayout, QHBoxLayout,
                             QHeaderView, QLabel, QLineEdit, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget)

from extensions.dataset_stats import scan, to_rows


class KPICard(QWidget):
    def __init__(self, title: str, value: str = '-', parent=None):
        super().__init__(parent)
        self.setStyleSheet('QWidget{background:#f7f8fa;border:1px solid #e3e6ea;'
                           'border-radius:4px;}')
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(2)
        self.value_label = QLabel(value)
        f = QFont(); f.setPointSize(16); f.setBold(True)
        self.value_label.setFont(f)
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet('color:#666;font-size:9pt;')
        lay.addWidget(self.value_label)
        lay.addWidget(self.title_label)

    def set_value(self, v):
        self.value_label.setText(v)


class StatsDialog(QDialog):
    def __init__(self, parent=None, default_dir: str = ''):
        super().__init__(parent)
        self.setWindowTitle('数据统计与分析')
        self.resize(820, 640)
        self._build()
        if default_dir:
            self.dir_edit.setText(default_dir)
            self.refresh()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(12)

        row = QHBoxLayout()
        self.dir_edit = QLineEdit()
        self.dir_edit.setPlaceholderText('数据集根目录（含 images/ 与 labels/）')
        browse = QPushButton('浏览…')
        browse.clicked.connect(self.browse)
        self.range_combo = QComboBox()
        self.range_combo.addItems(['全部时间', '最近 7 天', '最近 30 天'])
        refresh = QPushButton('刷新')
        refresh.clicked.connect(self.refresh)
        row.addWidget(self.dir_edit, 1)
        row.addWidget(browse)
        row.addWidget(self.range_combo)
        row.addWidget(refresh)
        root.addLayout(row)

        self.cards = {}
        grid = QGridLayout()
        grid.setSpacing(10)
        titles = ['图片总数', '已标注图片', '标注完成率', '标注框总数', '平均每图框数', '类别数']
        for i, t in enumerate(titles):
            card = KPICard(t)
            self.cards[t] = card
            grid.addWidget(card, i // 3, i % 3)
        root.addLayout(grid)

        body = QHBoxLayout()
        body.setSpacing(14)

        self.class_table = QTableWidget(0, 3)
        self.class_table.setHorizontalHeaderLabels(['类别', '框数', '占比'])
        self.class_table.verticalHeader().setVisible(False)
        self.class_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.class_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        body.addWidget(self.class_table, 1)

        self.bin_table = QTableWidget(0, 2)
        self.bin_table.setHorizontalHeaderLabels(['每图框数', '图片数量'])
        self.bin_table.verticalHeader().setVisible(False)
        self.bin_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.bin_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        body.addWidget(self.bin_table, 1)
        root.addLayout(body, 1)

        foot = QHBoxLayout()
        self.summary_label = QLabel('尚未统计')
        self.summary_label.setStyleSheet('color:#666;')
        export = QPushButton('导出 CSV')
        export.clicked.connect(self.export)
        close = QPushButton('关闭')
        close.clicked.connect(self.close)
        foot.addWidget(self.summary_label, 1)
        foot.addWidget(export)
        foot.addWidget(close)
        root.addLayout(foot)

    def browse(self):
        d = QFileDialog.getExistingDirectory(self, '选择数据集目录', self.dir_edit.text())
        if d:
            self.dir_edit.setText(d)
            self.refresh()

    def refresh(self):
        root = self.dir_edit.text().strip()
        if not os.path.isdir(root):
            self.summary_label.setText('目录无效')
            return
        res = scan(root, days={0: None, 1: 7, 2: 30}.get(self.range_combo.currentIndex()))
        rows = dict(to_rows(res))
        for k, card in self.cards.items():
            card.set_value(rows.get(k, '-'))

        total = res.box_total or 1
        items = res.class_counter.most_common(12)
        self.class_table.setRowCount(len(items))
        for i, (name, n) in enumerate(items):
            for j, v in enumerate([name, str(n), '%.1f%%' % (n * 100.0 / total)]):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.class_table.setItem(i, j, item)

        bins = res.bins()
        self.bin_table.setRowCount(len(bins))
        for i, (label, n) in enumerate(bins):
            for j, v in enumerate([label, str(n)]):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.bin_table.setItem(i, j, item)

        self.summary_label.setText('共扫描 %d 张图片，%d 个标注框，%d 个文件无法解析'
                                   % (res.image_total, res.box_total, res.unparsable))

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, '导出统计结果', 'statistics.csv',
                                              'CSV 文件 (*.csv)')
        if not path:
            return
        with open(path, 'w', encoding='utf-8-sig') as f:
            f.write('指标,数值\n')
            for k, v in self.cards.items():
                f.write('%s,%s\n' % (k, v.value_label.text()))
            f.write('\n类别,框数\n')
            for i in range(self.class_table.rowCount()):
                f.write('%s,%s\n' % (self.class_table.item(i, 0).text(),
                                     self.class_table.item(i, 1).text()))
        self.summary_label.setText('已导出：%s' % os.path.basename(path))