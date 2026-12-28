# -*- coding: utf-8 -*-
"""仓库路径单一来源 + 训练数据自动解压。

所有路径均由本文件位置推导，与当前工作目录无关；clone 后无需配置即可运行。
data/training_data.zip 是唯一的训练图片包，首次用到训练数据时自动解压到
data/training_data/（该解压目录已被 .gitignore 忽略）。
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
