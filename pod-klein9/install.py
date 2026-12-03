"""Run with ComfyUI's Python: python install.py /path/to/ComfyUI"""
import json,os,pathlib,shutil,sys,urllib.request
root=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/workspace/runpod-slim/ComfyUI').resolve()
if not (root/'main.py').is_file():raise SystemExit('ComfyUIが見つかりません。python install.py /ComfyUIのパス')
base=pathlib.Path(__file__).resolve().parent
files=[
 ('black-forest-labs/FLUX.2-klein-9B','flux-2-klein-9b.safetensors','diffusion_models'),
 ('Comfy-Org/flux2-klein-9B','split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors','text_encoders'),
 ('Comfy-Org/flux2-klein-9B','split_files/vae/flux2-vae.safetensors','vae')]
if '--loras' in sys.argv:
 files += [('NO8D/HighResolution','HighResolution9B.safetensors','loras'),('reverentelusarca/detail-enhancer-flux-klein-9b','klein_9b_enhancer_v2.safetensors','loras')]
token=os.environ.get('HF_TOKEN','').strip()
headers={'User-Agent':'FRAME-Klein9-Pod/1.0'}
if token:headers['Authorization']='Bearer '+token
# Resolve every source to an immutable revision before downloading.
sources=[]
for repo,name,folder in files:
 req=urllib.request.Request('https://huggingface.co/api/models/'+repo,headers=headers)
 with urllib.request.urlopen(req,timeout=60) as response:meta=json.load(response)
 sources.append((repo,meta['sha'],name,folder))
for repo,revision,name,folder in sources:
 dst=root/'models'/folder/pathlib.PurePosixPath(name).name;dst.parent.mkdir(parents=True,exist_ok=True)
 url=f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
 req=urllib.request.Request(url,headers=headers)
 try:
  with urllib.request.urlopen(req,timeout=120) as response:
   expected=int(response.headers.get('Content-Length','0'))
   if expected and dst.exists() and dst.stat().st_size==expected:
    print('Present:',dst.name,flush=True);continue
   if expected and shutil.disk_usage(dst.parent).free<expected+2*1024**3:raise RuntimeError('ディスク空き容量が不足しています。')
   tmp=dst.with_suffix(dst.suffix+'.part');count=0
   print('Downloading:',dst.name,flush=True)
   with tmp.open('wb') as out:
    while block:=response.read(8*1024*1024):out.write(block);count+=len(block)
   if expected and count!=expected:raise RuntimeError('ダウンロードサイズが一致しません。再実行してください。')
   tmp.replace(dst)
 except urllib.error.HTTPError as e:
  raise SystemExit(f'{dst.name}: HTTP {e.code}。9Bの利用規約に同意し、Pod内でHF_TOKENを設定してください。') from None
node=root/'custom_nodes'/'frame_klein_size';node.mkdir(parents=True,exist_ok=True)
shutil.copy2(base/'frame_klein_size.py',node/'__init__.py')
wf=root/'user'/'default'/'workflows';wf.mkdir(parents=True,exist_ok=True)
for f in base.glob('FRAME-*.json'):shutil.copy2(f,wf/f.name)
print('導入完了。ComfyUIを再起動してFRAME-Klein9-I2I.jsonを開いてください。GPU生成は未検証です。')
print('既存のComfyUI/PyTorch/H3/FlashVSR環境は変更していません。')
