# -*- coding: utf-8 -*-
"""批量自动标注对话框。"""
from __future__ import annotations

import os
from typing import List

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                             QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                             QHeaderView, QLabel, QLineEdit, QMessageBox,
                             QProgressBar, QPushButton, QSpinBox, QTableWidget,
                             QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget)

from extensions.batch_worker import BatchOptions, BatchWorker, list_images
from extensions.detector import probe
from extensions.prompt_parser import parse_prompt


class BatchDialog(QDialog):
    def __init__(self, parent=None, classes: List[str] = None,
                 default_dir: str = ''):
        super().__init__(parent)
        self.setWindowTitle('批量自动标注')
        self.resize(760, 660)
        self.classes = list(classes or [])
        self.worker = None
        self._build()
        if default_dir:
            self.dir_edit.setText(default_dir)
            self.refresh_count()

    # ---------- 界面 ----------
    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row = QHBoxLayout()
        self.dir_edit = QLineEdit()
        self.dir_edit.setPlaceholderText('选择待标注图片所在文件夹')
        btn = QPushButton('浏览…')
        btn.clicked.connect(self.browse)
        row.addWidget(self.dir_edit)
        row.addWidget(btn)
        holder = QWidget(); holder.setLayout(row)
        form.addRow('图片文件夹', holder)

        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText('例如：给这批图片标注人和汽车')
        self.prompt_edit.textChanged.connect(self.on_parse)
        form.addRow('标注提示词', self.prompt_edit)
        root.addLayout(form)

        tip = QLabel('提示词只能匹配类别清单中已有的类别，未识别的词不会写入标注。')
        tip.setStyleSheet('color:#666;')
        root.addWidget(tip)

        self.match_table = QTableWidget(0, 4)
        self.match_table.setHorizontalHeaderLabels(['类别', '编号', '匹配方式', '置信度'])
        self.match_table.verticalHeader().setVisible(False)
        self.match_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.match_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.match_table.setFixedHeight(150)
        root.addWidget(self.match_table)

        self.undefined_label = QLabel('未识别：无')
        self.undefined_label.setStyleSheet('color:#a33;')
        root.addWidget(self.undefined_label)

        opts = QGroupBox('参数')
        grid = QFormLayout(opts)
        self.conf_spin = QSpinBox()
        self.conf_spin.setRange(5, 95)
        self.conf_spin.setValue(35)
        self.conf_spin.setSuffix(' %')
        grid.addRow('置信度阈值', self.conf_spin)

        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(['Pascal VOC（同名 XML）', 'YOLO（labels/*.txt）'])
        grid.addRow('输出格式', self.fmt_combo)

        self.overwrite_check = QCheckBox('覆盖已有标注文件（默认跳过）')
        grid.addRow('已有标注', self.overwrite_check)

        self.count_label = QLabel('待处理图片：0 张')
        grid.addRow('任务规模', self.count_label)
        root.addWidget(opts)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        root.addWidget(self.progress)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(96)
        self.log.setPlainText('推理环境：%s' % probe())
        root.addWidget(self.log)

        bar = QHBoxLayout()
        self.start_btn = QPushButton('开始标注')
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton('停止')
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        close_btn = QPushButton('关闭')
        close_btn.clicked.connect(self.close)
        bar.addStretch(1)
        bar.addWidget(self.start_btn)
        bar.addWidget(self.stop_btn)
        bar.addWidget(close_btn)
        root.addLayout(bar)

    # ---------- 交互 ----------
    def browse(self):
        d = QFileDialog.getExistingDirectory(self, '选择图片文件夹', self.dir_edit.text())
        if d:
            self.dir_edit.setText(d)
            self.refresh_count()

    def refresh_count(self):
        n = len(list_images(self.dir_edit.text()))
        self.count_label.setText('待处理图片：%d 张' % n)

    def on_parse(self, text: str):
        if not text.strip():
            self.match_table.setRowCount(0)
            self.undefined_label.setText('未识别：无')
            return
        res = parse_prompt(text, self.classes)
        self.match_table.setRowCount(len(res.matches))
        method_cn = {'exact': '完全匹配', 'alias': '同义词', 'contain': '包含关系', 'fuzzy': '模糊匹配'}
        for i, m in enumerate(res.matches):
            for j, v in enumerate([m.name, str(m.class_id), method_cn.get(m.method, m.method),
                                   '%.1f' % m.score]):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.match_table.setItem(i, j, item)
        self.undefined_label.setText('未识别：' + ('、'.join(res.undefined) if res.undefined else '无'))

    def start(self):
        folder = self.dir_edit.text().strip()
        if not os.path.isdir(folder):
            QMessageBox.warning(self, '路径无效', '请选择存在的图片文件夹。')
            return
        res = parse_prompt(self.prompt_edit.text(), self.classes)
        if not res.matches:
            QMessageBox.warning(self, '类别为空', '提示词未匹配到任何类别，请修改后重试。')
            return
        opts = BatchOptions(
            folder=folder,
            class_ids=res.class_ids,
            class_names=self.classes,
            conf=self.conf_spin.value() / 100.0,
            fmt='txt' if self.fmt_combo.currentIndex() == 1 else 'xml',
            overwrite=self.overwrite_check.isChecked(),
        )
        self.log.append('开始处理：%s' % folder)
        self.worker = BatchWorker(opts, self)
        self.worker.progressed.connect(self.on_progress)
        self.worker.messaged.connect(lambda m: self.log.append(m))
        self.worker.finished_with.connect(self.on_done)
        self.worker.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop(self):
        if self.worker:
            self.worker.stop()

    def on_progress(self, done, total, name):
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        self.log.append('[%d/%d] %s' % (done, total, name))

    def on_done(self, summary):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.log.append('完成：成功 %d，跳过 %d，失败 %d，写入 %d 个框'
                        % (summary.done, summary.skipped, summary.failed, summary.boxes))
        if summary.errors:
            self.log.append('失败示例：' + summary.errors[0])