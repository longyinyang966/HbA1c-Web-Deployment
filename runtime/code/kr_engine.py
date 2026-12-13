"""Stage41F-3 local inference, strictly frozen models. No training or new clinical analysis."""
import hashlib,json,math,os,sys,shutil,tempfile,importlib.util,importlib.metadata as md
from pathlib import Path
FEATURES=['I5_age_years','I5_female','I5_bmi_kg_m2','I5_waist_cm','I5_current_smoker','I7_education_3level','I7_hypertension_history','I10_sbp_mmHg','I10_dbp_mmHg','I10_sedentary_min_day']
METHODS={'S5_KR':('I5','M29',5),'S7_KR':('I7','M24',7),'S10_KR':('I10','M29',10)}
S17='Stage17_20261117T114840580832Z'; BASE=Path('05_Modeling_and_Validation/01_Korea_Experiments')/S17
PIPE=Path('13_Code_and_Environment/11_Pipeline_Execution'); SUPPORT=PIPE/'stage_support/Stage41/Korean_Integration'; STAGES=PIPE/'stages'
DEV=Path('04_Analysis_Ready_Data/Stage10_20261116T083038_296643Z/Development/KNHANES_DEVELOPMENT_I10_COMMON.parquet')
ENV={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
BOUNDS=[(20,80),(0,1),(5,150),(20,300),(0,1),(1,3),(0,1),(40,300),(0,200),(0,1440)]
TOL=1e-6

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def safe(root,p):
    root=Path(root).resolve();p=root/Path(p);need(p.resolve().is_relative_to(root),'Unsafe path');return p

def verify(root,paths):
    for p,h in paths.items():
        x=safe(root,p);need(x.is_file() and sha(x)==h,'Hash mismatch/missing: '+str(p))

def columns(mid):
    if mid not in METHODS:raise ValueError('Unknown Korean model')
    return FEATURES[:METHODS[mid][2]]
def validate(mid,x):
    fs=columns(mid)
    if not isinstance(x,dict) or set(x)!=set(fs):raise ValueError('Exact complete predictor set required')
    for f in fs:
        v=x[f];lo,hi=BOUNDS[FEATURES.index(f)]
        if type(v) not in (float,int) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid predictor: '+f)
        if f in (FEATURES[1],FEATURES[4],FEATURES[6]) and v not in (0,1):raise ValueError('Invalid binary code')
        if f==FEATURES[5] and v not in (1,2,3):raise ValueError('Invalid education code')
        if f==FEATURES[0] and v!=int(v):raise ValueError('Age must be an integer')
    if mid=='S10_KR' and x[FEATURES[7]]<=x[FEATURES[8]]:raise ValueError('Paired BP invalid')
    return {f:x[f] for f in fs}
def band(mid,p,thresholds):
    if mid!='S5_KR':return None
    if type(p) not in (float,int) or not math.isfinite(p) or not 0<=p<=1:raise ValueError('Invalid probability')
    return 'low' if p<thresholds['P60'] else 'middle' if p<thresholds['P80'] else 'high'
def fixtures():
    # Invented profiles only; no data-derived examples or outcomes.
    profiles=[[30,0,22,77,0,3,0,110,70,240],[55,1,27,91,0,2,1,135,82,480],[75,0,31,106,1,1,1,150,90,660],[40,1,24,82,1,3,0,118,78,360],[65,1,29,98,0,1,0,142,85,720],[20,0,19,69,0,2,0,105,65,180]]
    return {mid:[dict(zip(columns(mid),r[:len(columns(mid))])) for r in profiles] for mid in METHODS}

class Engine:
    def __init__(self,root,pins):
        self.root=Path(root).resolve();self.pins=pins;self.tmp=None;self.models={};self.signed={};self.versions={};self.fits={}
        need(all(os.environ.get(k)==v for k,v in ENV.items()) and 'KMP_DUPLICATE_LIB_OK' not in os.environ,'Use registered launcher for isolated runtime settings')
        verify(self.root,pins['korean_lineage']);m=read(self.root/BASE/'Freeze_Manifest.json'); reg=read(self.root/BASE/'KR_Frozen_S5_S7_S10.json');
        a=read(next(self.root.glob('14_Quality_Control_and_Audit/Stage17/Approvals/Scientific_Freeze/'+S17+'/Stage17_Scientific_Freeze_APPROVED*.json')))
        need(m['run_id']==reg['run_id']==a['run_id']==S17 and m['KR2024_accessed'] is False and a['KR2024_accessed'] is False and a['run_manifest_sha256']==sha(self.root/BASE/'Freeze_Manifest.json') and a['status']=='STAGE17_SCIENTIFIC_FREEZE_APPROVED_WITH_LIMITATIONS','Stage17 signed lineage mismatch')
        for mid,(info,method,_) in METHODS.items():
            w=reg['frozen_winners'][mid];need(w['method_id']==method and w['information_set']==info and mid in a['frozen_champion_models'],'Wrong champion '+mid)
            prefix=(BASE/'Models'/mid).as_posix()+'/';files={n:h for n,h in m['files_sha256'].items() if n.startswith(prefix)}
            actual={p.relative_to(self.root).as_posix() for p in (self.root/BASE/'Models'/mid).rglob('*') if p.is_file()};need(files and set(files)==actual,'Frozen model file inventory mismatch '+mid);verify(self.root,files);self.signed.update(files)
            fit=read(self.root/BASE/'Models'/mid/'Fit_Complete.json');need(fit['task_id']==mid and fit['method_id']==method and fit['information_set']==info and fit['calibration']=='NONE_PREDICT_PROBA' and fit['holdout_KR2024_accessed'] is False,'Fit identity mismatch')
            need(fit['development_probability_sanity_ONLY_NOT_PERFORMANCE']['probability_rounded_8dp_sha256']==pins['history_fingerprints'][mid],'Historical probability fingerprint mismatch')
            for pkg,version in fit['backend_versions'].items():
                actualv=md.version(pkg);need(actualv==version,'Backend version drift '+pkg+' expected '+str(version)+' actual '+str(actualv));self.versions[pkg]=actualv
            self.fits[mid]=fit
        # Original Stage13 metadata-only loader restores the original Stage12 pickle alias.
        p13=self.root/STAGES/'Stage 13_Korea_I5_30_Algorithm_Development.py';spec=importlib.util.spec_from_file_location('stage13_stage41_kr',p13);s13=importlib.util.module_from_spec(spec);sys.modules[spec.name]=s13;spec.loader.exec_module(s13)
        stage12,_,_=s13.upstream(self.root,need_data=False,do_full_audit=False);sys.modules['stage12_frozen_for_stage17']=stage12;sys.modules[stage12.__name__]=stage12
        need(all(list(stage12.SETS[info])==columns(mid) for mid,(info,_,_) in METHODS.items()),'Korean feature order mismatch')
        import joblib
        from autogluon.tabular import TabularPredictor
        self.tmp=tempfile.TemporaryDirectory(prefix='stage41_kr_verified_')
        try:
            for mid,(_,method,_) in METHODS.items():
                folder=self.root/BASE/'Models'/mid;copy=Path(self.tmp.name)/mid;shutil.copytree(folder,copy)
                for p in copy.rglob('*'):
                    if p.is_file():need(sha(p)==self.signed[(BASE/'Models'/mid/p.relative_to(copy)).as_posix()],'Verified copy mismatch')
                desc=read(copy/'Model_Descriptor.json');need(desc['algorithm']==method and desc['kind']==('autogluon' if method=='M29' else 'pytabkit'),'Descriptor mismatch')
                prep=joblib.load(copy/'fitted_preprocessor.joblib');est=TabularPredictor.load(str(copy/'autogluon')) if method=='M29' else joblib.load(copy/'fitted_estimator.joblib');self.models[mid]=(prep,est)
        except BaseException:self.close();raise
    def close(self):
        self.models.clear()
        if self.tmp:self.tmp.cleanup();self.tmp=None
    def score_frame(self,mid,d):
        import numpy as np
        prep,est=self.models[mid];x=prep.transform(d[columns(mid)].copy());raw=est.predict_proba(x,as_multiclass=False) if METHODS[mid][1]=='M29' else est.predict_proba(x);v=np.asarray(raw,dtype=float)
        if v.ndim==2:need(v.shape==(len(d),2),'Probability shape');v=v[:,1]
        need(v.shape==(len(d),) and np.isfinite(v).all() and ((v>=0)&(v<=1)).all(),'Invalid frozen probabilities');return v
    def predict(self,mid,x):
        import pandas as pd
        x=validate(mid,x);return float(self.score_frame(mid,pd.DataFrame([x],columns=columns(mid)))[0])
    def history(self):
        import pandas as pd,numpy as np
        # Match Stage16 cohort stable sort; no outcome column accessed; no records exported.
        d=pd.read_parquet(self.root/DEV,columns=['period','participant_id',*FEATURES]);d['period']=d.period.astype(str);d['participant_id']=d.participant_id.astype(str)
        need(len(d)==8243 and d.period.value_counts().to_dict()=={'2022':3874,'2023':4369} and not d.duplicated(['period','participant_id']).any(),'Development replay roster mismatch')
        d=d.sort_values(['period','participant_id'],kind='mergesort').reset_index(drop=True);out=[]
        for mid in METHODS:
            v=self.score_frame(mid,d);actual=hashlib.sha256(np.ascontiguousarray(np.round(v,8),dtype='<f8').tobytes()).hexdigest();exp=self.pins['history_fingerprints'][mid];out.append(dict(model=mid,n=len(v),expected=exp,actual=actual,passed=actual==exp));print(mid,'historical fingerprint', 'PASS' if actual==exp else 'FAIL',flush=True)
        return out
    def synthetic(self):
        import pandas as pd
        out=[]
        for mid,rows in fixtures().items():
            batch=self.score_frame(mid,pd.DataFrame(rows,columns=columns(mid)))
            for i,x in enumerate(rows):
                p=self.predict(mid,x);err=abs(p-float(batch[i]));out.append(dict(model=mid,case=i,input=x,batch=float(batch[i]),singleton=p,abs_error=err,passed=err<=TOL))
        return out
