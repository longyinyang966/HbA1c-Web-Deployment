#!/usr/bin/env python3
"""Independent PRIVATE loopback candidate; no participant data or training."""
import argparse, hashlib, importlib.util, importlib.metadata as md, json, os, sys, threading, urllib.request, urllib.error
from pathlib import Path
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false';os.environ.pop('KMP_DUPLICATE_LIB_OK',None)
sys.path.insert(0,str(BASE/'code'))
def need(v,m):
    if not v:raise RuntimeError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def verify():
    m=read(BASE/'Manifest.json');need(m['public_release'] is False,'Private candidate only')
    for rel,h in m['files_sha256'].items():
        p=BASE/rel;need(p.resolve().is_relative_to(BASE) and p.is_file() and not p.is_symlink() and sha(p)==h,'Asset mismatch: '+rel)
    actual={p.relative_to(BASE).as_posix() for p in (BASE/'Models').rglob('*') if p.is_file()}
    need(actual=={p for p in m['files_sha256'] if p.startswith('Models/')},'Model inventory changed')
    for pkg,v in m['runtime_pins'].items():need(md.version(pkg)==v,'Version mismatch: '+pkg)
    return m

def load():
    verify()
    import kr_engine as ke
    import joblib
    from autogluon.tabular import TabularPredictor
    spec=importlib.util.spec_from_file_location('stage12_signed_stage13',BASE/'code/stage12.py')
    stage=importlib.util.module_from_spec(spec);sys.modules[spec.name]=stage;sys.modules['stage12_frozen_for_stage17']=stage;spec.loader.exec_module(stage)
    engine=ke.Engine.__new__(ke.Engine);engine.models={}
    for mid,(info,method,n) in ke.METHODS.items():
        need(list(stage.SETS[info])==ke.columns(mid),'Feature order mismatch')
        f=BASE/'Models'/mid;fit=read(f/'Fit_Complete.json');desc=read(f/'Model_Descriptor.json')
        need(fit['task_id']==mid and fit['method_id']==method and fit['information_set']==info and fit['calibration']=='NONE_PREDICT_PROBA' and fit['holdout_KR2024_accessed'] is False,'Fit identity mismatch')
        need(desc['algorithm']==method and desc['kind']==('autogluon' if method=='M29' else 'pytabkit'),'Descriptor mismatch')
        prep=joblib.load(f/'fitted_preprocessor.joblib');est=TabularPredictor.load(str(f/'autogluon')) if method=='M29' else joblib.load(f/'fitted_estimator.joblib');engine.models[mid]=(prep,est)
        print('LOADED',mid,flush=True)
    return engine

def main():
    a=argparse.ArgumentParser();mode=a.add_mutually_exclusive_group(required=True);mode.add_argument('--verify',action='store_true');mode.add_argument('--serve',action='store_true');a.add_argument('--port',type=int,default=8772);args=a.parse_args()
    engine=load();import kr_engine as ke,kr_web
    from serve_visual import compose,sha as hash_bytes
    original=(BASE/'web/original.html').read_bytes();page=compose(original);need(hash_bytes(page)==read(BASE/'Manifest.json')['final_html_sha256'],'Final HTML changed')
    need(page==(BASE/'web/index.html').read_bytes(),'Composed page mismatch')
    thresholds=read(BASE/'web/Approved_Reference_Thresholds.json')['thresholds']['KR']
    need(0<=thresholds['P60']<=thresholds['P80']<=1,'Invalid thresholds')
    if args.serve:
        with kr_web.create_server(engine,page,thresholds,args.port) as server:
            print('PRIVATE_LOOPBACK_READY http://127.0.0.1:'+str(server.server_port)+'/',flush=True);server.serve_forever()
        return
    expected=read(BASE/'evidence/Synthetic_Model_Comparison.json');need(len(expected['rows'])==18,'Expected 18 reference cases');need(all(expected['thresholds'][k]==thresholds[k] for k in ('P60','P80')),'Reference thresholds mismatch')
    import pandas as pd
    checks=[]
    def ck(name,ok,detail=None):
        checks.append({'name':name,'pass':bool(ok),'detail':detail});print(('PASS ' if ok else 'FAIL ')+name,flush=True)
    for mid in ke.METHODS:
        rows=[r for r in expected['rows'] if r['model']==mid];need(len(rows)==6,'Expected 6 cases per strategy')
        vals=engine.score_frame(mid,pd.DataFrame([r['input'] for r in rows],columns=ke.columns(mid)))
        for i,r in enumerate(rows):
            p=engine.predict(mid,r['input']);err=max(abs(p-r['singleton']),abs(float(vals[i])-r['singleton']),abs(p-float(vals[i])));ck(f'{mid} synthetic {i}',err<=ke.TOL,err)
    with kr_web.create_server(engine,page,thresholds,0) as srv:
        thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start();url=f'http://127.0.0.1:{srv.server_port}'
        def request(path,body=None,origin=None):
            headers={} if body is None else {'Origin':origin or url,'X-Stage41-Research':'1','Content-Type':'application/json'}
            r=urllib.request.Request(url+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
            try:
                with urllib.request.urlopen(r,timeout=150) as f:return f.status,f.read()
            except urllib.error.HTTPError as e:return e.code,e.read()
        try:
            status,data=request('/');ck('Final HTML over HTTP',status==200 and data==page)
            status,data=request('/api/health');ck('Health',status==200 and set(json.loads(data)['models'])==set(ke.METHODS))
            for r in expected['rows']:
                mid=r['model'];body=dict(model=mid,input=r['input'],eligible=True,context='routine',current_sbp=None,current_dbp=None)
                status,data=request('/api/kr/predict',body);result=json.loads(data);ok=status==200 and result.get('model')==mid and abs(result.get('probability',-1)-r['singleton'])<=ke.TOL and result.get('band')==ke.band(mid,r['singleton'],thresholds) and result.get('clinical_use') is False and result.get('probability_scale')=='native_M0';ck(f'{mid} HTTP case {r["case"]}',ok)
            for name,change in [('ineligible',{'eligible':False}),('urgent',{'context':'urgent'}),('high BP',{'current_dbp':121}),('unknown model',{'model':'bad'}),('extra input',{'input':{**body['input'],'extra':0}})]:
                status,_=request('/api/kr/predict',{**body,**change});ck('Reject '+name,status==400)
            status,_=request('/api/kr/predict',body,'https://invalid.example');ck('Reject foreign origin',status==403)
        finally:srv.shutdown();thread.join()
    verify();passed=sum(c['pass'] for c in checks);report={'status':'PASS_PRIVATE_RUNTIME' if passed==len(checks) else 'FAIL_PRIVATE_RUNTIME','checks':checks,'passed':passed,'total':len(checks),'public_release':False,'platform':sys.platform,'python':sys.version.split()[0]}
    (BASE/'Runtime_Verification.json').write_text(json.dumps(report,indent=2)+'\n');print(report['status'],passed,'/',len(checks),flush=True);need(passed==len(checks),'Runtime verification failed')
if __name__=='__main__':main()
