import os
import sys
import librosa
import numpy as np
import pandas as pd

# ---- 文字化け対策（PowerShellでも安定） ----
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

def extract_features(audio_path, target_sr=16000):
    """
    音声の基本特徴量を抽出して辞書で返す。
    - srを固定して再サンプリング（比較の公平性）
    - mono=Trueでモノラル化
    """
    # librosa.load: 長いファイルでも安定するように設定
    y, sr = librosa.load(audio_path, sr=target_sr, mono=True, res_type="kaiser_fast")

    # 基本特徴量
    rms = float(librosa.feature.rms(y=y).mean())
    zcr = float(librosa.feature.zero_crossing_rate(y=y).mean())
    centroid = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())

    # MFCC系
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1)
    delta = librosa.feature.delta(mfcc).mean(axis=1)

    # ピッチ（簡易）
    pitch, _ = librosa.piptrack(y=y, sr=sr)
    pitch_mean = float(pitch[pitch > 0].mean()) if np.any(pitch > 0) else 0.0

    # 結果
    features = {
        "rms": rms,
        "zcr": zcr,
        "centroid": centroid,
        "pitch": pitch_mean,
    }
    for i, val in enumerate(mfcc_mean):
        features[f"mfcc{i}"] = float(val)
    for i, val in enumerate(delta):
        features[f"delta_mfcc{i}"] = float(val)

    return features

def infer_label_from_path(path_parts):
    """
    パスのパーツからラベルを推定。
    JVNVの手元構成が不明なので、先生のルール:
    'F1' があったら、その次のディレクトリ名をラベルにする。
    例: .../F1/Angry/xxx.wav → 'Angry'
    """
    if "F1" in path_parts:
        idx = path_parts.index("F1")
        if idx + 1 < len(path_parts):
            return path_parts[idx + 1]
    return "unknown"

def main():
    # 先生のベースディレクトリ（必要に応じて書き換えてOK）
    base_dir = r"C:\Users\songb\Documents\voicedata\jvnv_ver1\jvnv_v1"

    data = []
    wav_count = 0
    err_count = 0

    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith(".wav"):
                wav_count += 1
                path = os.path.join(root, file)  # ← 修正
                try:
                    feats = extract_features(path)
                    parts = path.split(os.sep)

                    label = infer_label_from_path(parts)
                    feats["label"] = label
                    feats["file_path"] = path
                    feats["file_name"] = file

                    data.append(feats)

                    # たまに進捗表示
                    if wav_count % 50 == 0:
                        print(f"[{wav_count} files] last: {path}")
                except Exception as e:
                    err_count += 1
                    print(f"Error with {path}: {e}")

    # DataFrame化
    df = pd.DataFrame(data)

    # 出力（UTF-8で統一／Excelでも開きたいならUTF-8-SIGでも可）
    out_csv = "jvnv_features_v1.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")

    print("------------------------------------------------")
    print(f"Total wav: {wav_count}, Errors: {err_count}")
    print(f"Saved: {os.path.abspath(out_csv)}")
    print("Done.")

if __name__ == "__main__":
    main()
