# Audio Emotion Features (JVNV)

JVNVコーパスの .wav から特徴量（RMS, ZCR, スペクトル重心, ピッチ, MFCC, ΔMFCC）を抽出して CSV に保存します。

## Setup
- Anaconda 環境推奨
```bash
conda create -n audio python=3.10 -y
conda activate audio
conda install -c conda-forge librosa soundfile numpy pandas -y

## Run
以下のコマンドで特徴量抽出を実行できます（Anaconda環境を想定）。
```bash
conda activate audio
python extract_jvnv_features.py

## Output
- 実行後に `jvnv_features_v1.csv` が生成されます。
- CSVは1行が1音声ファイルに対応し、以下のようなカラムを含みます:
  - `rms, zcr, centroid, pitch`
  - `mfcc0 ... mfcc12`
  - `delta_mfcc0 ... delta_mfcc12`
  - `label`（感情カテゴリ）
  - `file_path`（フルパス）
  - `file_name`（ファイル名）