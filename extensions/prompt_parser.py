# -*- coding: utf-8 -*-
"""提示词解析：把“给这批图标注人和车”这样的句子映射到已有类别。

设计约定：解析结果只能落在 classes.txt 已有的类别上，不允许凭空产生新类别，
否则写出的标注文件会引用不存在的类别编号，后续训练与统计都会失败。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

# 内置同义词表，键为规范化后的表达，值为类别名
SYNONYMS = {
    '人': 'person', '人员': 'person', '行人': 'person', '人物': 'person',
    'people': 'person', 'human': 'person', 'pedestrian': 'person',
    '车': 'car', '汽车': 'car', '轿车': 'car', '车辆': 'car', '小汽车': 'car',
    'automobile': 'car', 'vehicle': 'car',
    '卡车': 'truck', '货车': 'truck', 'lorry': 'truck',
    '公交车': 'bus', '巴士': 'bus', '客车': 'bus',
    '自行车': 'bicycle', '单车': 'bicycle', 'bike': 'bicycle',
    '摩托车': 'motorbike', '电动车': 'motorbike', 'motorcycle': 'motorbike',
    '狗': 'dog', '犬': 'dog', 'puppy': 'dog',
    '猫': 'cat', 'kitty': 'cat',
    '交通灯': 'traffic light', '信号灯': 'traffic light', '红绿灯': 'traffic light',
    '停车标志': 'stop sign', '禁行标志': 'stop sign',
    '椅子': 'chair', '凳子': 'chair',
}

MODIFIERS = [
    '请', '帮我', '需要', '把', '将', '对', '这批', '这些', '所有', '全部', '每张',
    '图片', '图像', '照片', '中', '里', '的', '进行', '标注', '框出', '标出', '识别',
    '只', '只需', '只要', '忽略', '不要', '不标', '一下', '任务', '是', '为', '和', '与',
    '给', '在', '这', '那', '按', '用', '从', '向', '里面', '其中', '包括', '比如', '例如',
    '出来', '标一下', '都', '分别', '一起', '同时', '另外', '其他', '其余', '逐张', '一张张',
]

SPLIT_PATTERN = re.compile(r'[，,、;；/]|和|与|及|以及|还有|\s+')


@dataclass
class Match:
    """一条解析结果。"""

    name: str
    class_id: int
    method: str          # exact / alias / contain / fuzzy
    score: float
    phrase: str = ''


@dataclass
class ParseResult:
    """整体解析结果。"""

    matches: List[Match] = field(default_factory=list)
    undefined: List[str] = field(default_factory=list)

    @property
    def class_ids(self) -> List[int]:
        return sorted({m.class_id for m in self.matches})

    @property
    def names(self) -> List[str]:
        return [m.name for m in self.matches]


def normalize(text: str) -> str:
    """全角转半角、去标点、统一小写。"""
    out = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            code = 32
        elif 0xFF01 <= code <= 0xFF5E:
            code -= 0xFEE0
        out.append(chr(code))
    s = ''.join(out).lower()
    s = re.sub(r'[“”"\'。．.！!？?：:（）()\[\]【】]', ' ', s)
    return s


def split_phrases(text: str) -> List[str]:
    return [p.strip() for p in SPLIT_PATTERN.split(text) if p.strip()]


def strip_modifiers(phrase: str) -> str:
    s = phrase
    for w in sorted(MODIFIERS, key=len, reverse=True):
        s = s.replace(w, ' ')
    return ' '.join(s.split())


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _match_one(phrase: str, classes: List[str]) -> Optional[Match]:
    low = phrase.lower().strip()
    if not low:
        return None
    for idx, name in enumerate(classes):
        if low == name.lower():
            return Match(name, idx, 'exact', 1.0, phrase)
    if low in SYNONYMS:
        target = SYNONYMS[low]
        for idx, name in enumerate(classes):
            if name.lower() == target.lower():
                return Match(name, idx, 'alias', 0.9, phrase)
    for idx, name in enumerate(classes):
        n = name.lower()
        if low in n or n in low:
            return Match(name, idx, 'contain', 0.8, phrase)
    best, best_d = None, 99
    for idx, name in enumerate(classes):
        d = edit_distance(low, name.lower())
        if d < best_d:
            best, best_d = idx, d
    if best is not None and best_d <= 2:
        return Match(classes[best], best, 'fuzzy', 0.6, phrase)
    return None


def parse_prompt(prompt: str, classes: Iterable[str]) -> ParseResult:
    """解析提示词，返回命中的类别与未能识别的短语。"""
    class_list = [c for c in classes if c]
    result = ParseResult()
    seen = set()
    for raw in split_phrases(normalize(prompt)):
        phrase = strip_modifiers(raw)
        if not phrase:
            continue
        m = _match_one(phrase, class_list)
        if m is None:
            if phrase not in result.undefined:
                result.undefined.append(phrase)
            continue
        if m.name in seen:
            continue
        seen.add(m.name)
        result.matches.append(m)
    return result