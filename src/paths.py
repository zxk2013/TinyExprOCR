# -*- coding: utf-8 -*-
"""仓库路径单一来源 + 训练数据自动解压。

所有路径均由本文件位置推导，与当前工作目录无关；clone 后无需配置即可运行。
data/training_data.zip 是基础训练图片包，首次用到训练数据时自动解压到
data/training_data/（该解压目录已被 .gitignore 忽略）。

0.2 新增：data/24.zip 是带主图/分图/索引三元组的迭代数据集，
由 ensure_24() 解压到 data/24/（随仓库分发，也可现场从 zip 复原）。
"""
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
ASSETS = os.path.join(ROOT, "assets")
DATA = os.path.join(ROOT, "data")
DOCS = os.path.join(ROOT, "docs")
OUT_DIR = os.path.join(ROOT, "outputs")
DATA_DIR = os.path.join(DATA, "training_data")
DATA_ZIP = os.path.join(DATA, "training_data.zip")

# 0.2：24.zip 索引集合（24 张主图 + 480 张分割后切片 + index.jsonl）
D24_ZIP = os.path.join(DATA, "24.zip")
D24 = os.path.join(DATA, "24")
D24_INDEX = os.path.join(D24, "index.jsonl")
SEG_POLICY = os.path.join(MODELS, "seg_index.json")

os.makedirs(OUT_DIR, exist_ok=True)


def ensure_data():
    """确保 data/training_data/ 存在；不存在则从唯一的数据包自动解压。"""
    if os.path.isdir(DATA_DIR):
        return DATA_DIR
    if not os.path.exists(DATA_ZIP):
        raise FileNotFoundError(
            "缺少训练数据包：%s\n请确认仓库 data/ 目录完整（从 GitHub 克隆时勿使用 LFS 占位文件）。"
            % DATA_ZIP)
    with zipfile.ZipFile(DATA_ZIP) as z:
        z.extractall(DATA)
    return DATA_DIR


def ensure_24():
    """确保 data/24/ 完整；缺失时从 data/24.zip 复原（保留中文/特殊符号文件名）。

    24.zip 的目录结构直接映射到 data/24/：主图平铺、切片在 分割后/ 下、
    index.jsonl 给出 filename / source / corners 三元组。一律以索引遍历，
    不以 glob 扫描（部分主图以 '.' 开头，glob 会漏）。
    """
    if os.path.isdir(D24) and os.path.exists(D24_INDEX):
        return D24
    if not os.path.exists(D24_ZIP):
        raise FileNotFoundError(
            "缺少 24 索引数据集：%s（0.2 版本必需）" % D24_ZIP)
    with zipfile.ZipFile(D24_ZIP) as z:
        z.extractall(DATA)
    return D24
