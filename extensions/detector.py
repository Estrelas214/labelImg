# -*- coding: utf-8 -*-
"""检测器封装：加载 YOLO 权重并对单张图片推理。

ultralytics 属于可选依赖，未安装时构造函数抛出 DetectorUnavailable，
由界面给出明确提示，而不是让程序在后台静默失败。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence


class DetectorUnavailable(RuntimeError):
    """运行环境缺少推理依赖或权重文件。"""


@dataclass
class Detection:
    """一次检测结果，坐标为原图像素坐标。"""

    label: str
    score: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def as_points(self):
        return [[self.xmin, self.ymin], [self.xmax, self.ymax]]


class YoloDetector:
    def __init__(self, weights: str = 'weights/current.pt', device: str = 'cpu'):
        if not os.path.exists(weights):
            raise DetectorUnavailable('未找到权重文件：%s' % weights)
        try:
            from ultralytics import YOLO  # 延迟导入，避免启动即失败
        except Exception as exc:  # pragma: no cover - 取决于运行环境
            raise DetectorUnavailable(
                '未安装推理依赖 ultralytics，请执行 pip install -r requirements-ai.txt'
            ) from exc
        self._model = YOLO(weights)
        self._device = device
        self.weights = weights

    def detect(self, image_path: str, conf: float = 0.35,
               class_ids: Optional[Sequence[int]] = None) -> List[Detection]:
        kwargs = {'conf': conf, 'verbose': False, 'device': self._device}
        if class_ids:
            kwargs['classes'] = list(class_ids)
        results = self._model.predict(image_path, **kwargs)
        out: List[Detection] = []
        for r in results:
            names = r.names
            if r.boxes is None:
                continue
            for b in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                cls_id = int(b.cls[0].item())
                out.append(Detection(names.get(cls_id, str(cls_id)),
                                     float(b.conf[0].item()), x1, y1, x2, y2))
        return out


def probe(weights: str = 'weights/current.pt') -> str:
    """返回一段可直接展示给用户的状态文字。"""
    if not os.path.exists(weights):
        return '未找到权重文件，批量标注不可用'
    try:
        import ultralytics  # noqa: F401
    except Exception:
        return '未安装 ultralytics，批量标注不可用'
    return '推理环境就绪'