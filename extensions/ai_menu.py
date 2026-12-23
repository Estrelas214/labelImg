# -*- coding: utf-8 -*-
"""在 labelImg 主窗口上挂载“智能标注”菜单。

原工程的文件结构保持不变，扩展功能全部通过本模块注入，卸载时只需不导入。
"""
from __future__ import annotations

import os

from PyQt5.QtWidgets import QAction


def install(window) -> None:
    classes = list(getattr(window, 'label_hist', []) or [])
    default_dir = os.path.dirname(window.current_path()) if window.current_path() else ''

    menu = window.menuBar().addMenu('智能标注')

    def open_batch():
        from extensions.ui_batch import BatchDialog
        dlg = BatchDialog(window, classes=classes, default_dir=default_dir)
        dlg.exec_()

    def open_review():
        from extensions.ui_review import ReviewDialog
        dlg = ReviewDialog(window, window=window)
        dlg.exec_()

    def open_stats():
        from extensions.ui_dashboard import StatsDialog
        dlg = StatsDialog(window, default_dir=default_dir)
        dlg.exec_()

    a1 = QAction('批量自动标注…', window)
    a1.triggered.connect(open_batch)
    a2 = QAction('纠错复核…', window)
    a2.triggered.connect(open_review)
    a3 = QAction('数据统计与分析…', window)
    a3.triggered.connect(open_stats)
    menu.addAction(a1)
    menu.addAction(a2)
    menu.addSeparator()
    menu.addAction(a3)