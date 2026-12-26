# h3-obvpm-timeline-runpod

OBVPM Timeline（chanon/comfyui-obvpm-timeline）をPodで試すための**単独インストーラー**。
モデルは SenseNovaRealita-TriPrism（4ステップ前提のRef2VAマージ）を使い、
公式ワークフロー `h3_obvpm_timeline_r2v_v0.1.4-007A` をそのモデル向けに調整して入れる
（4ステップ / Euler、Turbo LoRAなし、生成VAEもfp16、ref_image_size=match、日本語メモ付き）。

入るもの（モデル合計43.27GB、全ファイルSHA256検証付き）:

- SenseNovaRealita-TriPrism INT8 ConvRot モデル 21.06GB
- Qwen3-VL 32B CLIP 15.69GB
- 動画VAE（fp16）5.21GB / 音声VAE 0.61GB
- 潜在アップスケーラー 0.69GB / ライブプレビュー用 taeh3 0.02GB
- ComfyUI 本体（固定リビジョン）+ 専用venv、`/opt/h3-obvpm-timeline` に隔離
- カスタムノード7パック（全てコミット固定、起動時にホワイトリストでこの7つだけ読み込む）:
  comfyui-obvpm-timeline / comfyui-obvpm / ComfyUI-KJNodes /
  Comfyui_Minimax_h3_latent_Upscaler / ComfyUI-MiniMax-H3-Turbo /
  ComfyUI-Spectrum-MiniMax-H3 / rgthree-comfy
- ワークフロー: `H3-OBVPM-Timeline-SenseNova.json`

同じPodに既存の `/opt/h3-*` 環境（SenseNova / TriPRISM / fused等）がある場合、
同一モデルファイルは再ダウンロードせずシンボリックリンクで流用する（SHA256は検証する）。

## 使い方（Podのターミナルで1行）

```bash
curl -fL --retry 3 https://raw.githubusercontent.com/yoko85yoko85yoko85-debug/h3-obvpm-timeline-runpod/main/install.sh -o /tmp/install-obvpm-timeline.sh && bash /tmp/install-obvpm-timeline.sh
```

条件: Linux x86_64 / root / Python 3.11–3.13 / NVIDIA 24GB以上 / CUDA13対応ドライバ /
コンテナディスク空き80GiB以上（150GB推奨。既存モデル流用時はその分少なくてよい）。

開いたら Workflows から `H3-OBVPM-Timeline-SenseNova.json` を開き、
「Picture 1」に参照画像を入れてプロンプトを書き換え、Queueで1テイク生成する。
結果プレビューで確認してタイムラインに追加し、クリップを選んで
Extend / Prepend / Bridge / Loop を選んでまたQueue、が基本の流れ。
詳しくはワークフロー内の日本語メモ参照。

- SenseNovaでの動作は未検証。まず5秒・小さいサイズで1回延長まで試すこと
- テイクは `output/<project_folder>/` に MP4 + `.mctx`（潜在サイドカー）のペアで保存される。
  `.mctx` を消すと後からの延長品質が落ちる
- RunPodテンプレートの認証プロキシ（8188）配下では内部18188で起動し、同じURL/パスワードで開ける
- 他のモデルが動いているPodで実行すると、そのComfyUIは止まってこちらが8188を取る
  （ファイルは消えない。戻すときは元の環境の `restart-comfyui.sh`）
- 再起動だけしたいとき: `bash /opt/h3-obvpm-timeline/restart-comfyui.sh`

出典: chanon/comfyui-obvpm-timeline（ワークフロー007A、コミット固定で取得してパッチ）、
モデルは OliviaRossi の SenseNovaRealita-TriPrism ほか各配布元（SHA256検証付き）。
