# ELMA v4 qualitative check app

ELMA v4 の指定9シーケンスを、参照動画・HML3D 22-joint skeleton・修正版テキストで確認する読み取り専用 Flask アプリです。アノテーションの保存機能はありません。スケルトンは公式FlowMDM/HumanML3D実装と同じkinematic chain、root中心化、床面、カメラ角度、GT/予測配色を使用します。ブラウザ表示では20 fpsのフレーム間を補間して滑らかに再生します。

データはリポジトリへ複製せず、デフォルトで次のNAS上の絶対パスを参照します。

- ELMA v4: `/mnt/nas4/shun/ELMA/v4`
- 参照動画: `/mnt/nas4/shun/ELMA/ELMA_test_visualize/tracks`
- GUIアップロード: `/mnt/nas4/shun/ELMA/elma-check-app-uploads`

## 起動

```bash
cd /home/shun/elma-check-app
uv sync
./run.sh --port 18090
```

ブラウザで `http://127.0.0.1:18090/` を開きます。

## FlowMDM予測を追加

画面右下の「FlowMDM予測を追加」から、現在表示中のケースへ `results.npy` を1ファイルずつ追加できます。検証に成功するとGTの隣にすぐ表示され、ファイルはNAS上の `/mnt/nas4/shun/ELMA/elma-check-app-uploads/<case_id>/` に保持されます。

CLIからまとめて指定する場合は、以下の方法も利用できます。

FlowMDM標準の `results.npy`（`motion`, `text`, `lengths` を含む辞書）を読み込めます。ケースごとのディレクトリを置いたrootを指定します。

```text
/path/to/predictions/
├── C00003983/results.npy
├── C00008709/results.npy
└── C00012274/results.npy
```

```bash
./run.sh --port 18090 --prediction 'FlowMDM=/path/to/predictions'
```

複数モデルは `--prediction` を繰り返します。

```bash
./run.sh \
  --prediction 'FlowMDM=/path/to/flowmdm' \
  --prediction 'Ablation=/path/to/ablation'
```

ファイル名が任意の場合は `{case_id}` テンプレートも使えます。

```bash
./run.sh --prediction 'FlowMDM=/path/to/{case_id}/my_results.npy'
```

対応形状は FlowMDM の `[N, 22, 3, T]`、単体の `[22, 3, T]`、HML3Dの `[T, 22, 3]` です。複数 repetition はそれぞれ別パネルに表示します。
