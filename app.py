import os, sys, json, time, math, threading, hashlib, re, traceback, platform
from pathlib import Path
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import streamlit as st
from streamlit.components.v1 import declare_component
st.set_page_config(page_title='HbA1c Research Web Application',layout='wide')
ROOT=Path(__file__).resolve().parent
RUNTIME=ROOT/'runtime'
sys.path.insert(0,str(RUNTIME))

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def restore_frozen_parts(manifest):
    import gzip, tempfile
    runtime_pins=json.loads((RUNTIME/'Manifest.json').read_text())['files_sha256']
    targets={'runtime/Models/S5_KR/autogluon/models/ExtraTreesEntr/model.pkl', 'runtime/Models/S5_KR/autogluon/models/ExtraTreesGini/model.pkl'}
    recipes=manifest['reconstructed_model_files']
    if set(recipes)!=targets:raise RuntimeError('Unexpected reconstruction inventory')
    for n,recipe in sorted(recipes.items()):
        target=ROOT/n
        if target.is_symlink() or not target.resolve().is_relative_to(RUNTIME):raise RuntimeError('Unsafe model output')
        expected=runtime_pins[n.removeprefix('runtime/')]
        if recipe['sha256']!=expected:raise RuntimeError('Frozen model pin mismatch')
        if target.is_file() and sha(target)==expected:continue
        fd,tmp=tempfile.mkstemp(prefix='.restore-',dir=RUNTIME)
        try:
            h=hashlib.sha256();total=0
            with os.fdopen(fd,'wb') as out:
                for part in recipe['parts']:
                    if not part.startswith('model_parts/') or part not in manifest['files_sha256']:raise RuntimeError('Unpinned model chunk')
                    with gzip.open(ROOT/part,'rb') as f:
                        while block:=f.read(1024*1024):
                            total+=len(block)
                            if total>recipe['size']:raise RuntimeError('Model exceeds frozen length')
                            h.update(block);out.write(block)
            if total!=recipe['size'] or h.hexdigest()!=expected:raise RuntimeError('Reconstructed model SHA-256 mismatch: '+n)
            target.parent.mkdir(parents=True,exist_ok=True)
            os.replace(tmp,target)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    print('HBA1C_INIT reconstructed model SHA-256 PASS 2/2',flush=True)

@st.cache_resource(show_spinner=False)
def load_frozen():
    print("HBA1C_INIT stage=deployment_integrity python="+platform.python_version()+" system="+platform.system()+" arch="+platform.machine(), flush=True)
    manifest=json.loads((ROOT/'Deployment_Manifest.json').read_text())
    for n,h in manifest['files_sha256'].items():
        p=ROOT/n
        if not p.is_file() or p.is_symlink():raise RuntimeError('Deployment file missing or symlink: '+n)
        with p.open('rb') as f: prefix=f.read(80)
        if prefix.startswith(b'version https://git-lfs.github.com/spec/v1'):raise RuntimeError('Unresolved Git LFS pointer: '+n)
        if sha(p)!=h:raise RuntimeError('Deployment SHA-256 mismatch: '+n)
    print('HBA1C_INIT stage=deployment_integrity PASS',flush=True)
    if sys.version_info[:2]!=(3,12):raise RuntimeError('Frozen deployment requires Python 3.12; recreate Streamlit app with Python 3.12')
    restore_frozen_parts(manifest)
    import run_private as rp
    from kr_engine import METHODS, TOL, band
    print('HBA1C_INIT stage=runtime_integrity_and_versions',flush=True)
    print('HBA1C_INIT stage=model_loading (includes runtime integrity and version verification)',flush=True)
    engine=rp.load()
    print('HBA1C_INIT stage=synthetic_reference_checks',flush=True)
    thresholds=rp.read(RUNTIME/'web/Approved_Reference_Thresholds.json')['thresholds']['KR']
    rows=rp.read(RUNTIME/'evidence/Synthetic_Model_Comparison.json')['rows']
    if len(rows)!=18 or any(sum(r['model']==m for r in rows)!=6 for m in METHODS):raise RuntimeError('Synthetic reference inventory mismatch')
    for r in rows:
        p=float(engine.predict(r['model'],r['input']))
        if not math.isfinite(p) or not 0<=p<=1 or abs(p-r['singleton'])>TOL:raise RuntimeError('Frozen model reference mismatch')
    print('HBA1C_INIT PASS 18/18 synthetic reference checks',flush=True)
    return engine,thresholds,threading.Lock()

st.caption('Private research preview · hypothetical profiles only · not for clinical use. Korean inputs are transmitted to the hosted service; do not enter personal or identifiable information.')
try:
    with st.spinner('Loading and checking the frozen research models…'):
        engine,thresholds,lock=load_frozen()
except Exception as exc:
    print('HBA1C_INIT FAILED '+type(exc).__name__,file=sys.stderr,flush=True)
    traceback.print_exc(file=sys.stderr)
    st.error('Frozen model initialization or integrity check failed. No substitute predictions are provided.')
    st.stop()
from kr_web import context_check
from kr_engine import band
st.caption('Frozen Korean models: 18/18 synthetic reference checks passed at initialization. Cloud browser and concurrency validation pending.')
component=declare_component('hba1c_research',path=str(ROOT/'frontend'))
if 'hba1c_reply' not in st.session_state:st.session_state.hba1c_reply=None
if 'hba1c_last' not in st.session_state:st.session_state.hba1c_last=0.0

def process(event):
    if not isinstance(event,dict) or set(event)!={'id','body'}:return 400,{'error':'Invalid research request'}
    try:
        if len(json.dumps(event['body'],allow_nan=False).encode())>8192:raise ValueError()
        mid,x=context_check(event['body'])
    except (ValueError,TypeError,KeyError,OverflowError,RuntimeError):return 400,{'error':'Invalid or ineligible hypothetical profile'}
    now=time.monotonic()
    if now-st.session_state.hba1c_last<0.4:return 429,{'error':'Please reduce request frequency'}
    st.session_state.hba1c_last=now
    if not lock.acquire(timeout=2):return 429,{'error':'Research service busy; retry'}
    try:
        p=float(engine.predict(mid,x))
        if not math.isfinite(p) or not 0<=p<=1:raise ValueError()
        return 200,{'model':mid,'probability':p,'band':band(mid,p,thresholds),'probability_scale':'native_M0','clinical_use':False}
    except Exception:return 503,{'error':'Frozen inference unavailable; no substitute prediction.'}
    finally:lock.release()

event=component(ready=True,reply=st.session_state.hba1c_reply,key='hba1c_fixed',default=None)
if isinstance(event,dict) and isinstance(event.get('id'),str) and re.fullmatch(r'[A-Za-z0-9.-]{1,100}',event['id']):
    old=st.session_state.hba1c_reply
    if old is None or old['id']!=event['id']:
        status,body=process(event)
        st.session_state.hba1c_reply={'id':event['id'],'status':status,'body':body}
        st.rerun()
