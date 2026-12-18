"""Nạp pipeline được lưu trước hoặc sau khi đổi tên thư mục."""
import sys
from importlib import import_module
import joblib

def load_pipeline(path):
    aliases = {
        "models": "Mo_hinh",
        "models.random_forest": "Mo_hinh.04_Random_Forest",
        "models.random_forest.v2": __name__,
        "models.random_forest.v2.train_random_forest": __name__ + ".train_random_forest",
    }
    for alias, target in aliases.items():
        sys.modules.setdefault(alias, import_module(target))
    return joblib.load(path)
