#!/usr/bin/env bash
# OBVPM Timeline (chanon/comfyui-obvpm-timeline) trial installer for RunPod Pods.
# Standalone: own ComfyUI + venv in /opt/h3-obvpm-timeline, SenseNovaRealita-TriPrism
# (native 4-step Ref2VA merge) as the model, official OBVPM r2v workflow 007A patched
# to that model (4 steps / Euler, turbo off, fp16 video VAE for generation too).
# Custom nodes are whitelisted: only the 7 packs the workflow needs are loaded.
# Model files already present in a sibling /opt/h3-* install are symlinked, not re-downloaded.
set -euo pipefail
# Template CUDA13.2 pip constraints apply to its own venv, not this isolated one.
# Only this script's environment is changed; Jupyter and the template are untouched.
unset PIP_CONSTRAINT PIP_BUILD_CONSTRAINT PIP_EXTRA_INDEX_URL PIP_INDEX_URL PYTHONPATH
export PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
H3_POD_DIR="${H3_POD_DIR:-/opt/h3-obvpm-timeline}"
H3_PORT="${H3_PORT:-8188}"
H3_NO_START="${H3_NO_START:-0}"
if [[ "${1:-}" == "--help" ]]; then
  echo 'Usage: bash install.sh; optional H3_POD_DIR=/opt/h3-obvpm-timeline H3_PORT=8188 H3_NO_START=1'
  echo 'Requires Linux x86_64, root, Python3.11-3.13, NVIDIA24GB+, CUDA13-compatible driver, at least80GB free on container disk.'
  exit 0
fi
[[ $(id -u) == 0 ]] || { echo 'Run in the Pod Jupyter Terminal as root (or sudo bash this script).'; exit 1; }
command -v python3 >/dev/null || { echo 'Select a PyTorch/ComfyUI Pod template with Python3.11-3.13.'; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA GPU was not detected; do not use a CPU Pod.'; exit 1; }
export H3_POD_DIR H3_PORT H3_NO_START
python3 - <<'PREFLIGHT'
import os,pathlib,re,shutil,subprocess,sys,platform
if not (3,11)<=sys.version_info[:2]<=(3,13):raise SystemExit('Python3.11-3.13 is required. Existing Jupyter Python is not modified.')
if platform.system()!='Linux' or platform.machine() not in ('x86_64','amd64'):raise SystemExit('Linux x86_64 Pod is required.')
if not shutil.which('apt-get'):raise SystemExit('Use a Debian/Ubuntu based PyTorch Pod template.')
if not os.environ['H3_PORT'].isdigit() or not 1024<=int(os.environ['H3_PORT'])<=65535:raise SystemExit('H3_PORT must be1024-65535.')
text=subprocess.check_output(['nvidia-smi'],text=True)
m=re.search(r'CUDA Version:\s*(\d+)\.(\d+)',text)
if not m or int(m[1])<13:raise SystemExit('This host driver does not report CUDA13 support. Choose a GPU host/template supporting CUDA13; no host driver will be changed by this script.')
root=pathlib.Path(os.environ['H3_POD_DIR']).resolve()
if root in (pathlib.Path('/'),pathlib.Path('/opt'),pathlib.Path('/workspace'),pathlib.Path('/root')):raise SystemExit('Use a dedicated installation directory, not a system root.')
if root.exists() and any(root.iterdir()) and not (root/'.h3-obvpm-managed').exists():raise SystemExit('Installation directory already contains unmanaged files; choose a different H3_POD_DIR.')
root.mkdir(parents=True,exist_ok=True)
known={'diffusion_models/SenseNova_Realita_V1_x_TriPRISM_TurboFusion_realism_pruned_int8_convrot.safetensors':21057666872,'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors':15687142551,'vae/minimax_h3_video_vae_fp16.safetensors':5207808496,'vae/minimax_h3_audio_vae_fp32.safetensors':605254808}
reused=sum(size for rel,size in known.items() if any((sib/rel).is_file() and (sib/rel).stat().st_size==size for sib in pathlib.Path('/opt').glob('h3-*/ComfyUI/models')))
need=max(25*1024**3,80*1024**3-reused)
if shutil.disk_usage(root).free<need and not (root/'.h3-obvpm-managed').exists():raise SystemExit('At least '+str(round(need/1024**3))+'GiB free is required for first installation (150GB container disk recommended; existing /opt/h3-* models are reused).')
(root/'.h3-obvpm-managed').touch()
print('Install location:',root,'; free GiB:',round(shutil.disk_usage(root).free/1024**3,1))
PREFLIGHT
mkdir -p "$H3_POD_DIR/tmp" "$H3_POD_DIR/cache/hf"
export H3_POD_DIR H3_PORT H3_NO_START HF_HOME="$H3_POD_DIR/cache/hf" TMPDIR="$H3_POD_DIR/tmp"
exec 9>"$H3_POD_DIR/install.lock"
flock -n 9 || { echo 'Another OBVPM Timeline install is already running.'; exit 1; }
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git ffmpeg python3-venv build-essential libgomp1
if [[ ! -x "$H3_POD_DIR/venv/bin/python" ]]; then python3 -m venv "$H3_POD_DIR/venv"; fi
PYTHON="$H3_POD_DIR/venv/bin/python"
if [[ ! -d "$H3_POD_DIR/ComfyUI/.git" ]]; then
  git init "$H3_POD_DIR/ComfyUI"
  git -C "$H3_POD_DIR/ComfyUI" remote add origin https://github.com/Comfy-Org/ComfyUI.git
fi
COMFY_REV=da8bd08e48deee74d9f6c3bc00aed365b00ec209
if [[ $(git -C "$H3_POD_DIR/ComfyUI" rev-parse HEAD 2>/dev/null || true) != "$COMFY_REV" ]]; then
  if [[ -n $(git -C "$H3_POD_DIR/ComfyUI" status --porcelain --untracked-files=no) ]]; then echo 'ComfyUI has tracked local edits; not overwriting them.'; exit 1; fi
  git -C "$H3_POD_DIR/ComfyUI" fetch --depth 1 origin "$COMFY_REV"
  git -C "$H3_POD_DIR/ComfyUI" checkout --detach "$COMFY_REV"
fi
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0 torchvision==0.26.0
printf '%s\n' 'torch==2.11.0' 'torchvision==0.26.0' > "$H3_POD_DIR/torch-constraints.txt"
"$PYTHON" -m pip install -c "$H3_POD_DIR/torch-constraints.txt" -r "$H3_POD_DIR/ComfyUI/requirements.txt" huggingface-hub==0.36.0
"$PYTHON" - <<'CHECKGPU'
import torch
if not torch.cuda.is_available():raise SystemExit('CUDA initialization failed; models have NOT been downloaded.')
p=torch.cuda.get_device_properties(0)
if p.total_memory<22*1024**3:raise SystemExit('Use a24GB-class GPU or larger for this original H3 setup.')
print('GPU:',p.name,'VRAM GiB:',round(p.total_memory/1024**3,2),'torch:',torch.__version__)
CHECKGPU

cat > "$H3_POD_DIR/models.json" <<'H3_EMBED_MODELS_JSON'
{
  "files": [
    {
      "repo": "OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion",
      "revision": "fed198c7d052ee63f531205a93da9c5d6819466e",
      "hf_path": "SenseNova_Realita_V1_x_TriPRISM_TurboFusion_realism_pruned_int8_convrot.safetensors",
      "path": "diffusion_models/SenseNova_Realita_V1_x_TriPRISM_TurboFusion_realism_pruned_int8_convrot.safetensors",
      "size": 21057666872,
      "sha256": "b0119b00ea8f9673597e47fe840f827044e5a39f1eefd3dac044a49ff2a8b4e2"
    },
    {
      "repo": "Comfy-Org/MiniMax-H3",
      "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
      "path": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
      "size": 15687142551,
      "sha256": "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"
    },
    {
      "repo": "Comfy-Org/MiniMax-H3",
      "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
      "path": "vae/minimax_h3_audio_vae_fp32.safetensors",
      "size": 605254808,
      "sha256": "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"
    },
    {
      "repo": "Comfy-Org/MiniMax-H3",
      "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
      "path": "vae/minimax_h3_video_vae_fp16.safetensors",
      "size": 5207808496,
      "sha256": "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"
    },
    {
      "repo": "LBH-123-AI/Minimax_h3_latent_Upscaler",
      "revision": "ac1ced10fad08fc720546129b2470cbc1d9979dc",
      "hf_path": "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
      "path": "latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
      "size": 690592672,
      "sha256": "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2"
    },
    {
      "repo": "t8star/Taeh3-Comfy",
      "revision": "d2d91ae1882a05d98645c912d60441a282cfdb48",
      "hf_path": "models/vae_approx/taeh3.safetensors",
      "path": "vae_approx/taeh3.safetensors",
      "size": 22709752,
      "sha256": "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13"
    }
  ]
}

H3_EMBED_MODELS_JSON

cat > "$H3_POD_DIR/workflow.py" <<'H3_EMBED_WORKFLOW_PY'
"""Fetch the official OBVPM Timeline r2v workflow (pinned commit) and patch it
for SenseNovaRealita-TriPrism: model file, 4 steps / Euler, turbo off,
fp16 video VAE for generation, ref_image_size=match, Japanese note + titles."""
import json, urllib.request
from pathlib import Path

MODEL = 'SenseNova_Realita_V1_x_TriPRISM_TurboFusion_realism_pruned_int8_convrot.safetensors'
STOCK = 'minimax_h3_ref2va_pruned_int8_convrot.safetensors'
URL = ('https://raw.githubusercontent.com/chanon/comfyui-obvpm-timeline/'
       '068a97b4786daef8d67277fe323297fb86d54a3f/workflows/'
       'h3_obvpm_timeline_r2v_v0.1.4-007A.json')

NOTE = """## OBVPM Timeline（SenseNova版）の使い方
- まず左の「Picture 1」に参照画像を入れて、プロンプト欄を書き換える
- サイズは aspect_ratio / megapixels（初期値 16:9 / 0.5MP）、
  1クリップの長さはタイムライン側の duration_seconds（初期値5秒）
- Queueで1テイク生成 → 結果プレビューで確認 → タイムラインに追加
- クリップを選んで Extend（後ろに足す）/ Prepend（前に足す）/
  Bridge（間を作り直す）/ Loop（末尾→先頭）を選び、またQueue
- モデルはSenseNovaRealita-TriPrism固定（4ステップ/Euler、Turboなし）。
  「H3 Model」の上書きを切ると素のRef2VA指定に戻るが、そのファイルは入っていない
- アップスケールはタイムラインの upscaling をONにしてQueue
  （全体を潜在のまま拡大＋refine。refineも4ステップ）
- テイクは output/<project_folder>/ に MP4 + .mctx のペアで保存される。
  .mctx を消すと後からの延長品質が落ちるので消さないこと
- SenseNovaでの動作は未検証。まず5秒・小さいサイズで1回延長まで試すこと"""

def patch_presets(node, label):
    w = node['widgets_values']
    w[0] = w[0].replace(STOCK, MODEL)
    values = json.loads(w[2])
    values.update(model=MODEL, turbo_loader='off', steps=4,
                  sampler='euler', scheduler='simple')
    w[1] = label
    w[2] = json.dumps(values)
    w[3] = json.dumps({label: {k: v for k, v in values.items() if k != 'model'}})
    node['widgets_values'] = w

def write(root):
    root = Path(root)
    with urllib.request.urlopen(URL, timeout=60) as r:
        d = json.load(r)
    titles = {761: 'プロンプト・サイズ・プロジェクト名',
              1221: 'タイムライン（延長・前付け・ブリッジ・ループ）',
              1218: '結果プレビュー（生成したテイク）',
              1342: 'アップスケール結果 [skip]'}
    for n in d['nodes']:
        t = n['type']
        if t == 'UNETLoader':
            n['widgets_values'][0] = MODEL
        elif t == 'MiniMaxH3ReferenceToVideo':
            n['widgets_values'][4] = 'match'
        elif t == 'ValuePresets (obvpm)' and 'Generation' in (n.get('title') or ''):
            patch_presets(n, 'SenseNova 4 steps')
            n['title'] = '生成設定（SenseNova 4ステップ）'
        elif t == 'ValuePresets (obvpm)' and 'Upscale Engine' in (n.get('title') or ''):
            patch_presets(n, 'SenseNova 4 steps refine')
            n['title'] = 'アップスケール設定（SenseNova 4ステップ） [skip]'
        elif t == 'OverrideBundleValues (obvpm)':
            n['widgets_values'][0] = json.dumps(
                {'fields': ['model'], 'on': ['model'], 'values': {'model': MODEL}})
            n['title'] = 'H3 Model（SenseNova固定）'
        elif n['id'] == 752:  # H3 Load CLIP and VAE for Generation instance
            n['widgets_values'] = [x.replace('minimax_h3_video_vae_int8_convrot.safetensors',
                                            'minimax_h3_video_vae_fp16.safetensors')
                                   for x in n['widgets_values']]
        if n['id'] in titles:
            n['title'] = titles[n['id']]
    note = {'id': d['last_node_id'] + 1, 'type': 'MarkdownNote',
            'pos': [-1560, 4570], 'size': [290, 760], 'flags': {},
            'order': len(d['nodes']), 'mode': 0, 'inputs': [], 'outputs': [],
            'title': '使い方メモ（SenseNova版）', 'properties': {},
            'widgets_values': [NOTE], 'widgets_values_named': {'text': NOTE},
            'color': '#222', 'bgcolor': '#000'}
    d['nodes'].append(note)
    d['last_node_id'] = note['id']
    dest = root / 'ComfyUI/user/default/workflows'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'H3-OBVPM-Timeline-SenseNova.json').write_text(
        json.dumps(d, ensure_ascii=False, indent=2))
    print('Workflow installed: H3-OBVPM-Timeline-SenseNova.json '
          '(official 007A patched for SenseNova, 4 steps/Euler)', flush=True)

if __name__ == '__main__':
    import sys
    write(sys.argv[1])

H3_EMBED_WORKFLOW_PY

cat > "$H3_POD_DIR/manage.py" <<'H3_EMBED_MANAGE_PY'
"""Restart only an idle ComfyUI on the requested port, preserving other services."""
import argparse,json,os,signal,socket,subprocess,time,urllib.request,urllib.error
from pathlib import Path


def process_table(proc=Path('/proc')):
    result={}
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().split(b'\0');args=[a.decode(errors='replace') for a in args if a]
            cwd=os.readlink(p/'cwd');ppid=int(next(x for x in (p/'status').read_text().splitlines() if x.startswith('PPid:')).split()[1])
            result[int(p.name)]=(args,cwd,ppid)
        except (OSError,ValueError,StopIteration):pass
    return result


def is_comfy(args,cwd):
    if not args:return False
    return any(Path(a).name=='main.py' for a in args[1:]) and ('comfy' in cwd.lower() or any('comfy' in a.lower() for a in args))


def port_of(args):
    try:
        if '--port' in args:return int(args[args.index('--port')+1])
        return int(next(a.split('=',1)[1] for a in args if a.startswith('--port='))) if any(a.startswith('--port=') for a in args) else 8188
    except (ValueError,IndexError):return None


def ancestors(pid,table):
    result=set()
    while pid in table and pid not in result:
        result.add(pid);pid=table[pid][2]
    return result


def check_idle(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/queue',timeout=5) as r:d=json.load(r)
    except Exception:raise RuntimeError('Cannot confirm existing ComfyUI is idle; it was NOT stopped. Check its queue and retry.')
    if not isinstance(d.get('queue_running'),list) or not isinstance(d.get('queue_pending'),list):raise RuntimeError('Unrecognized ComfyUI queue response; no service was stopped.')
    if d.get('queue_running') or d.get('queue_pending'):
        raise RuntimeError('ComfyUI has running/queued work; it was NOT stopped. Finish it before retrying.')


def is_runpod_template():
    start=Path('/start.sh')
    return Path('/opt/comfyui-auth-proxy/auth_proxy.py').is_file() and start.is_file() and 'COMFYUI_INTERNAL_PORT=18188' in start.read_text()


def connection_config(public_port):
    if public_port==8188 and is_runpod_template():return 18188,'127.0.0.1',True
    return public_port,'0.0.0.0',False


def check_proxy(public_port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{public_port}/',timeout=5) as r:pass
    except urllib.error.HTTPError as e:
        if e.code==401:return
        raise RuntimeError('Template password proxy is not ready; no service was stopped.')
    except Exception:
        raise RuntimeError('Template password proxy is unavailable. Set COMFYUI_PASSWORD in Pod settings and let template startup complete. No service was stopped.')
    raise RuntimeError('Expected the template password proxy on public8188. Refusing to bypass it.')


def wait_for_port(listen,port,seconds=15):
    # Match aiohttp's listener semantics. Without SO_REUSEADDR, TIME_WAIT
    # connections from the old server can look like a live port owner.
    deadline=time.monotonic()+seconds
    while True:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:
                probe.bind((listen,port))
                return
            except OSError:
                if time.monotonic()>=deadline:
                    raise RuntimeError('A live listener still occupies port '+str(port)+'. No unrelated service was stopped. Run: ss -ltnp | grep '+str(port)) from None
        time.sleep(1)


def restart(root,port):
    public_port=port;port,listen,preserve_proxy=connection_config(public_port)
    if preserve_proxy:check_proxy(public_port)
    table=process_table();pids=[pid for pid,(args,cwd,_) in table.items() if is_comfy(args,cwd) and port_of(args)==port]
    if len(pids)>1:raise RuntimeError('Multiple ComfyUI processes on the selected port; no service was stopped.')
    if pids:
        pid=pids[0]
        if pid==1:raise RuntimeError('ComfyUI is container PID1; it was not stopped to avoid stopping the Pod. Use H3_PORT=8189 and expose that port instead.')
        check_idle(port);owned=ancestors(pid,table);supervised=False
        try:
            r=subprocess.run(['supervisorctl','status'],capture_output=True,text=True,timeout=15)
            for line in r.stdout.splitlines():
                words=line.split()
                if len(words)>3 and words[1]=='RUNNING' and words[2]=='pid':
                    parent=int(words[3].rstrip(','))
                    if parent in owned:
                        if 'comfy' not in words[0].lower() or any(parent in ancestors(child,table) and any('jupyter' in arg.lower() or 'filebrowser' in arg.lower() for arg in entry[0]) for child,entry in table.items()):
                            raise RuntimeError('ComfyUI is controlled by a shared/unknown service; no service was stopped.')
                        subprocess.run(['supervisorctl','stop',words[0]],check=True,timeout=60);supervised=True;break
        except FileNotFoundError:pass
        if not supervised:os.kill(pid,signal.SIGTERM)
        for _ in range(30):
            try:os.kill(pid,0)
            except ProcessLookupError:break
            time.sleep(1)
    # Refuse to kill a respawned process or an unrelated listener.
    wait_for_port(listen,port)
    env=os.environ.copy();env.update(HF_HOME=str(root/'cache/hf'),PYTHONUNBUFFERED='1')
    command=[str(root/'venv/bin/python'),str(root/'ComfyUI/main.py'),'--listen',listen,'--port',str(port),
             '--disable-all-custom-nodes','--whitelist-custom-nodes',
             'comfyui-obvpm-timeline','comfyui-obvpm','ComfyUI-KJNodes',
             'Comfyui_Minimax_h3_latent_Upscaler','ComfyUI-MiniMax-H3-Turbo',
             'ComfyUI-Spectrum-MiniMax-H3','rgthree-comfy','--disable-auto-launch']
    log=root/'comfyui.log'
    with log.open('ab',buffering=0) as f:
        process=subprocess.Popen(command,cwd=root/'ComfyUI',env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'comfyui.pid').write_text(str(process.pid))
    for _ in range(180):
        if process.poll() is not None:raise RuntimeError('ComfyUI exited. See '+str(log))
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/object_info',timeout=3) as r:info=json.load(r)
            required={'H3Timeline','H3MCtxApplyPins','H3TrimAndSaveVideoWithMCtx','H3ResultPreview',
                      'H3LivePreview','Bundle (obvpm)','ValuePresets (obvpm)','LoadImagesCompose (obvpm)',
                      'GetNode','SetNode','SeedNode','MinimaxH3LatentUpscaler3D','MiniMaxH3TurboLoRA',
                      'SpectrumApplyMiniMaxH3','Power Lora Loader (rgthree)','MiniMaxH3ReferenceToVideo'}
            missing=required-set(info)
            if missing:raise RuntimeError('Missing nodes (custom pack failed to load?): '+', '.join(sorted(missing)))
            for node,filename in [('UNETLoader','SenseNova_Realita_V1_x_TriPRISM_TurboFusion_realism_pruned_int8_convrot.safetensors'),
                                  ('VAELoader','minimax_h3_video_vae_fp16.safetensors'),
                                  ('H3LivePreview','taeh3.safetensors'),
                                  ('MinimaxH3LatentUpscaler3D','minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors')]:
                if filename not in json.dumps(info[node]):
                    raise RuntimeError('Model file not visible to '+node+': '+filename)
            print('READY: ComfyUI on public port '+str(public_port)+'; OBVPM Timeline nodes and model files verified. GPU generation remains untested on this Pod.',flush=True)
            return
        except (urllib.error.URLError,TimeoutError,ConnectionError):time.sleep(1)
    raise RuntimeError('ComfyUI did not become ready within 180s; see '+str(log))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=8188);a=p.parse_args()
    if not 1024<=a.port<=65535:raise SystemExit('Invalid port')
    restart(a.root,a.port)

H3_EMBED_MANAGE_PY

cat > "$H3_POD_DIR/setup.py" <<'H3_EMBED_SETUP_PY'
"""Download verified SenseNova + H3 CLIP/VAE + OBVPM upscale/preview assets; no generation."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from huggingface_hub import hf_hub_download
from workflow import write
ROOT=Path(sys.argv[1]);COMFY=ROOT/'ComfyUI'
MANIFEST=json.loads((ROOT/'models.json').read_text())

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(16*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def matches(path,spec):
    if not path.is_file() or path.stat().st_size!=spec['size']:return False
    marker=ROOT/'verified'/ (spec['sha256']+'.json')
    fingerprint={'size':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}
    if marker.exists() and json.loads(marker.read_text())==fingerprint:return True
    if digest(path)!=spec['sha256']:return False
    marker.parent.mkdir(parents=True,exist_ok=True);marker.write_text(json.dumps(fingerprint));return True


def main():
    # Reuse identical model files from a sibling /opt/h3-* install via symlink
    # (SHA256 is still verified below; a mismatch unlinks and downloads fresh).
    for spec in MANIFEST['files']:
        path=COMFY/'models'/spec['path']
        if path.exists():continue
        for sibling in sorted(Path('/opt').glob('h3-*/ComfyUI/models')):
            cand=sibling/spec['path']
            if cand.is_file() and cand.stat().st_size==spec['size']:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.symlink_to(cand.resolve())
                print('Link existing model from '+str(cand),flush=True)
                break
    missing=sum(spec['size'] for spec in MANIFEST['files'] if not (COMFY/'models'/spec['path']).is_file())
    if shutil.disk_usage(ROOT).free < missing+8*1024**3:raise RuntimeError('Insufficient container disk space for remaining model downloads plus8GiB headroom.')
    for spec in MANIFEST['files']:
        path=COMFY/'models'/spec['path']
        if matches(path,spec):print('Reuse verified: '+spec['path'],flush=True);continue
        if path.is_symlink():path.unlink()
        print('Downloading '+spec['path']+' ('+str(round(spec['size']/1e9,2))+' GB)',flush=True)
        downloaded=Path(hf_hub_download(repo_id=spec['repo'],filename=spec.get('hf_path',spec['path']),revision=spec.get('revision'),local_dir=COMFY/'models',force_download=path.exists()))
        if downloaded.resolve()!=path.resolve():
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():path.unlink()
            downloaded.replace(path);downloaded=path
        if not matches(downloaded,spec):raise RuntimeError('Model integrity mismatch: '+spec['path'])
        print('SHA256 OK: '+spec['path'],flush=True)
    write(ROOT)
    from PIL import Image,ImageDraw
    example=COMFY/'input/h3-obvpm-example.png';example.parent.mkdir(parents=True,exist_ok=True)
    if not example.exists():
        im=Image.new('RGB',(640,384),(190,204,210));d=ImageDraw.Draw(im);d.rectangle((0,250,640,384),fill=(144,105,72));d.rounded_rectangle((255,120,370,275),radius=20,fill=(231,223,202));d.ellipse((348,150,408,235),outline=(231,223,202),width=13);im.save(example)
    print('DOWNLOAD_COMPLETE: models and OBVPM Timeline workflow installed. No GPU generation has been submitted.',flush=True)

if __name__=='__main__':main()

H3_EMBED_SETUP_PY


# OBVPM Timeline dependency packs, pinned. Only these are whitelisted at launch.
install_pack() {
  local repo="$1" rev="$2" dir="$H3_POD_DIR/ComfyUI/custom_nodes/$3"
  if [[ ! -d "$dir/.git" ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/$repo.git"
  fi
  if [[ $(git -C "$dir" rev-parse HEAD 2>/dev/null || true) != "$rev" ]]; then
    git -C "$dir" fetch -q --depth 1 origin "$rev"
    git -C "$dir" checkout -q --detach "$rev"
  fi
  echo "Custom node pack ready: $3 @ ${rev:0:7}"
}
install_pack chanon/comfyui-obvpm-timeline 068a97b4786daef8d67277fe323297fb86d54a3f comfyui-obvpm-timeline
install_pack chanon/comfyui-obvpm baf0aa8f3cd220b1b882e91a7145e96d1af90300 comfyui-obvpm
install_pack kijai/ComfyUI-KJNodes 01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db ComfyUI-KJNodes
install_pack LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler f34cadb19f10fee7e36091b690cac39b4eb40573 Comfyui_Minimax_h3_latent_Upscaler
install_pack Larryvrh/ComfyUI-MiniMax-H3-Turbo 4274783a23afcfdbea3b4876cb79effd6c510785 ComfyUI-MiniMax-H3-Turbo
install_pack xmarre/ComfyUI-Spectrum-MiniMax-H3 7df883bb2361b7884ad789e97effd1dc37c8963a ComfyUI-Spectrum-MiniMax-H3
install_pack rgthree/rgthree-comfy 274be266c91a00b99123230ba6b7cba210e48fd5 rgthree-comfy
"$PYTHON" -m pip install -c "$H3_POD_DIR/torch-constraints.txt" -r "$H3_POD_DIR/ComfyUI/custom_nodes/ComfyUI-KJNodes/requirements.txt"

"$PYTHON" "$H3_POD_DIR/setup.py" "$H3_POD_DIR"
cat > "$H3_POD_DIR/restart-comfyui.sh" <<'RESTART'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/venv/bin/python" "$HERE/manage.py" --root "$HERE" --port "${H3_PORT:-8188}"
RESTART
chmod +x "$H3_POD_DIR/restart-comfyui.sh"
if [[ "$H3_NO_START" != 1 ]]; then
  "$H3_POD_DIR/restart-comfyui.sh"
else
  echo "Install complete. To start/restart only ComfyUI: bash $H3_POD_DIR/restart-comfyui.sh"
fi
printf '\nOpen the Pod HTTP service on port %s. In ComfyUI Workflows, open H3-OBVPM-Timeline-SenseNova.json. Put a reference image in Picture 1, edit the prompt, then Queue.\n' "$H3_PORT"
echo 'Models: 43.27GB (SenseNova 21.06 + CLIP 15.69 + VAEs 5.81 + latent upscaler 0.69 + taeh3 0.02); takes: '"$H3_POD_DIR/ComfyUI/output"
echo 'ComfyUI log: '"$H3_POD_DIR/comfyui.log"
echo 'Container disk is deleted when the Pod is terminated. Jupyter/FileBrowser were not restarted.'
