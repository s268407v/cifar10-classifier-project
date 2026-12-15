# CIFAR-10 Classifier Project

PyTorch公式チュートリアル「Training a Classifier」を参考に、CIFAR-10の画像を
CNNで10種類に分類するプログラムを、管理・テストしやすい構成に整理したものです。

## セットアップ

```bash
uv sync
```

## テスト

```bash
uv run pytest
```

## 学習と評価

```bash
uv run python -m cifar_project.train
```

初回実行時にCIFAR-10データセットが `data/` にダウンロードされます。
学習済みモデルは `models/cifar10_cnn.pth` に保存されます。

## ディレクトリ構成

- `src/cifar_project/model.py`: CNNモデルと正解率計算
- `src/cifar_project/train.py`: データ読み込み、学習、評価
- `tests/test_model.py`: モデルと正解率計算のテスト
- `pyproject.toml`: パッケージと開発用依存関係
