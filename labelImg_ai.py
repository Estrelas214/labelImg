#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""程序入口：启动 labelImg 主窗口并挂载智能标注菜单。

用法：
    python labelImg_ai.py                     # 空窗口启动
    python labelImg_ai.py <图片目录或图片路径>  # 启动后直接打开
"""
from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication

import labelImg
from extensions import ai_menu


def main():
    app = QApplication(sys.argv)
    win = labelImg.MainWindow(default_prefdef_class_file='data/predefined_classes.txt')
    win.show()
    ai_menu.install(win)
    target = None
    for arg in sys.argv[1:]:
        if not arg.startswith('-'):
            target = arg
            break
    if target:
        if target.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            win.load_file(target)
        else:
            win.import_dir_images(target)
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())