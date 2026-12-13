"""Append-only Korean panel and loopback-only HTTP adapter."""
from http.server import HTTPServer,BaseHTTPRequestHandler
import json,math,threading
from kr_engine import FEATURES,METHODS,BOUNDS,fixtures,band,validate

def context_check(body):
    if not isinstance(body,dict) or set(body)!={'model','input','eligible','context','current_sbp','current_dbp'}:raise ValueError('Invalid request structure')
    if body['eligible'] is not True:raise ValueError('Confirm hypothetical eligibility')
    c=body['context'];
    if c not in ('routine','unknown','urgent','symptoms','indicated'):raise ValueError('Unknown context')
    if c!='routine':raise ValueError('Clinical assessment takes priority; estimate withheld')
    for k,m in [('current_sbp',400),('current_dbp',300)]:
        v=body[k]
        if v is not None and (type(v) not in (int,float) or not math.isfinite(v) or not 1<=v<=m):raise ValueError('Invalid current BP')
    if (body['current_sbp'] or 0)>180 or (body['current_dbp'] or 0)>120:raise ValueError('Marked current BP; independent assessment first')
    if body['current_sbp'] is not None and body['current_dbp'] is not None and body['current_sbp']<=body['current_dbp']:raise ValueError('Check current paired BP')
    x=validate(body['model'],body['input'])
    if x.get('I10_sbp_mmHg',0)>180 or x.get('I10_dbp_mmHg',0)>120:raise ValueError('Marked study BP; independent assessment first')
    return body['model'],x

def create_server(engine,html,thresholds,port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def address_string(self):return 'loopback'
        def reply(self,status,data,ctype='application/json; charset=utf-8'):
            self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY');self.send_header('Referrer-Policy','no-referrer');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'");self.end_headers();self.wfile.write(data)
        def js(self,code,obj):self.reply(code,json.dumps(obj,allow_nan=False).encode())
        def host_ok(self):return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}'
        def do_GET(self):
            if not self.host_ok():return self.js(403,{'error':'Loopback host only'})
            if self.path=='/':return self.reply(200,html,'text/html; charset=utf-8')
            if self.path=='/api/health':return self.js(200,{'status':'ready','models':list(METHODS)})
            return self.js(404,{'error':'Not found'})
        def do_POST(self):
            origin=f'http://127.0.0.1:{self.server.server_port}'
            if not self.host_ok() or self.headers.get('Origin')!=origin or self.headers.get('X-Stage41-Research')!='1':return self.js(403,{'error':'Same-origin local requests only'})
            if self.path!='/api/kr/predict':return self.js(404,{'error':'Not found'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8192 or self.headers.get_content_type()!='application/json':raise ValueError('Invalid request size or type')
                body=json.loads(self.rfile.read(size));mid,x=context_check(body)
            except (ValueError,TypeError,KeyError,OverflowError):return self.js(400,{'error':'Invalid or ineligible research profile; check inputs and independent clinical context.'})
            try:
                p=engine.predict(mid,x);result={'model':mid,'probability':p,'band':band(mid,p,thresholds),'probability_scale':'native_M0','clinical_use':False};return self.js(200,result)
            except Exception:return self.js(503,{'error':'Frozen inference unavailable; no substitute prediction.'})
        def do_OPTIONS(self):return self.js(403,{'error':'Cross-origin requests are not allowed'})
    return HTTPServer(('127.0.0.1',port),Handler)

PANEL='''<section id="korea" class="panel hide"><h2>South Korea · Frozen model inference <small>韩国冻结模型推理</small></h2><p class="notice">Research demonstration only. Hypothetical profiles only. Korean models run through the original fitted estimators in a local Python process, not approximate JavaScript. No public or clinical release. 输入仅用于本机内存推理，不保存、不发送至外部。</p><div class="cols"><div><label>Country / model · 国家与信息策略<select id="krModel"><option value="S5_KR">Korea · I5 / S5 · AutoGluon (default)</option><option value="S7_KR">Korea · I7 / S7 · FT-Transformer</option><option value="S10_KR">Korea · I10 / S10 · AutoGluon</option></select></label><form id="krForm"><div id="krFields" class="fields"></div><label><input type="checkbox" id="krEligible"> Hypothetical adult aged 20+, no known diagnosed diabetes, not pregnant; eligibility known.</label><div class="context"><label>Independent clinical context<select id="krContext"><option value="unknown">Unknown / 未评估</option><option value="routine">No known symptoms or existing indication</option><option value="urgent">Potential emergency / 急症</option><option value="symptoms">Possible hyperglycemia symptoms</option><option value="indicated">Testing already indicated</option></select></label><div class="fields"><label>Current SBP (optional, mmHg)<input type="number" id="krCurrentSBP" min="1" max="400" step="any"></label><label>Current DBP (optional, mmHg)<input type="number" id="krCurrentDBP" min="1" max="300" step="any"></label></div><small>Unmeasured BP does not mean normal. Independent context is not a predictor. Numeric bounds are interface checks, not a validated clinical applicability range.</small></div><p><button id="krCalculate" type="submit">Calculate · 计算</button> <button id="krExample" type="button" class="secondary">Load hypothetical example</button></p></form><p id="krError" role="alert" class="err"></p></div><div class="stack" aria-live="polite"><div class="result"><div class="kicker">Korean native M0 probability</div><div id="krProb" class="big">—</div><p>Concurrent HbA1c ≥5.7% · not incident diabetes</p></div><div class="action" id="krRank" data-tone="neutral"><div class="kicker">Relative risk · 相对风险</div><h3 id="krBand">Not assessed · 待评估</h3><p id="krReference">S5 only: KNHANES 2022–2023 weighted reference (n=8,243; overlaps model training). Not a diagnostic or testing threshold.</p></div><div class="action" id="krSafety" data-tone="neutral"><div class="kicker">Independent safety context</div><h3 id="krSafetyTitle">Assess clinical context first</h3><p id="krSafetyText">Do not delay indicated testing. No Korean guideline-specific recommendation is implemented.</p></div><div class="factorbox"><h3>Model provenance</h3><p>Stage17 frozen M29 / M24 / M29 with original fitted preprocessing. No surrogate, re-fit, new calibration, or unvalidated explanation of feature contributions. S7/S10 probability only; S5 cutoffs do not apply. Real historical capacity summaries will be integrated separately.</p></div></div></div></section>'''
SCRIPT=r'''
const KR_SPEC=__SPEC__,KR_EXAMPLES=__EXAMPLES__,KR_CUTOFF=__THRESHOLDS__;
const ke=id=>document.getElementById(id);let krEpoch=0;
const krDefs=[['Age as released (years; use 80 for 80+)','年龄',20,80,1],['Recorded sex','记录性别',[[0,'Male'],[1,'Female']]],['BMI (kg/m²)','体质指数',5,150,'any'],['Measured waist (cm)','腰围',20,300,'any'],['Current cigarette smoking (≥100 lifetime + daily/occasional now)','当前吸烟',[[0,'No'],[1,'Yes']]],['Education (KNHANES edu)','教育',[[1,'Primary or middle school'],[2,'High school'],[3,'College graduate or higher']]],['Physician diagnosed hypertension','高血压病史',[[0,'No'],[1,'Yes']]],['Mean systolic BP (mmHg)','收缩压',40,300,'any'],['Mean diastolic BP (mmHg)','舒张压',0,200,'any'],['Usual daily sedentary time (min/day)','久坐',0,1440,'any']];
function krFixedBand(mid,p){if(mid!=='S5_KR'||typeof p!=='number'||!Number.isFinite(p)||p<0||p>1)return null;return p<KR_CUTOFF.P60?'low':p<KR_CUTOFF.P80?'middle':'high'}
function krNum(id){const e=ke(id);return !e||e.value===''?null:Number(e.value)}
function krSafetyState(){const c=ke('krContext').value,a=krNum('krCurrentSBP'),b=krNum('krCurrentDBP'),sa=krNum('kr_I10_sbp_mmHg'),sb=krNum('kr_I10_dbp_mmHg');if(c==='urgent')return ['red','Emergency assessment · 急症评估','For real emergency symptoms, seek emergency care immediately; do not wait for HbA1c screening.'];if(a>180||b>120||sa>180||sb>120)return ['red','Marked BP alert · 血压警报','Current or study BP needs independent assessment; do not wait for screening.'];if(c==='symptoms'||c==='indicated')return ['amber','Prompt clinical assessment / indicated testing','Do not defer indicated testing based on score.'];if(c!=='routine')return ['neutral','Assess clinical context first','Unknown context: no estimate.'];return ['neutral','Independent assessment required','BP '+(a===null||b===null?'not fully assessed; unknown does not mean normal.':'reported; this is not a complete clinical safety assessment.')+' No model-based testing timing.'];}
function krReset(){krEpoch++;ke('krProb').textContent='—';ke('krBand').textContent='Not assessed · 待评估';ke('krRank').dataset.tone='neutral';ke('krError').textContent='';ke('krCalculate').disabled=false;const [tone,title,msg]=krSafetyState();ke('krSafety').dataset.tone=tone;ke('krSafetyTitle').textContent=title;ke('krSafetyText').textContent=msg;}
function krRender(){const mid=ke('krModel').value,box=ke('krFields');box.replaceChildren();KR_SPEC[mid].forEach((f,i)=>{const d=krDefs[i],l=document.createElement('label');l.className='fieldcard';l.textContent=d[0]+' · '+d[1];let e;if(Array.isArray(d[2])){e=document.createElement('select');e.add(new Option('Select…',''));d[2].forEach(([v,t])=>e.add(new Option(t,v)))}else{e=document.createElement('input');e.type='number';e.min=d[2];e.max=d[3];e.step=d[4]};e.id='kr_'+f;e.required=true;l.append(e);box.append(l)});ke('krEligible').checked=false;krReset()}
ke('krModel').onchange=krRender;ke('krForm').oninput=krReset;ke('krForm').onchange=krReset;ke('krExample').onclick=()=>{const mid=ke('krModel').value;for(const [f,v] of Object.entries(KR_EXAMPLES[mid][0]))ke('kr_'+f).value=v;ke('krEligible').checked=true;ke('krContext').value='routine';ke('krCurrentSBP').value='';ke('krCurrentDBP').value='';krReset()};
ke('krForm').onsubmit=async e=>{e.preventDefault();krReset();const seq=krEpoch;if(krSafetyState()[0]!=='neutral'||ke('krContext').value!=='routine')return;if(!ke('krEligible').checked){ke('krError').textContent='Confirm hypothetical eligibility first.';return}if(!e.target.reportValidity())return;const mid=ke('krModel').value,x={};for(const f of KR_SPEC[mid]){const v=krNum('kr_'+f);if(v===null){ke('krError').textContent='Complete every predictor.';return}x[f]=v}if(location.protocol!=='http:'||location.hostname!=='127.0.0.1'){ke('krError').textContent='Start the registered local Python service; Korean inference unavailable from a standalone file.';return}ke('krCalculate').disabled=true;try{const r=await fetch('/api/kr/predict',{method:'POST',headers:{'Content-Type':'application/json','X-Stage41-Research':'1'},body:JSON.stringify({model:mid,input:x,eligible:true,context:ke('krContext').value,current_sbp:krNum('krCurrentSBP'),current_dbp:krNum('krCurrentDBP')})});const data=await r.json();if(seq!==krEpoch)return;if(!r.ok)throw Error(data.error||'Frozen inference unavailable');const p=data.probability,b=krFixedBand(mid,p);if(data.model!==mid||data.band!==b||!Number.isFinite(p)||p<0||p>1)throw Error('Response mismatch');ke('krProb').textContent=(100*p).toFixed(2)+'%';ke('krProb').dataset.raw=String(p);ke('krBand').textContent=b?{low:'Lower relative risk · 低相对风险',middle:'Intermediate relative risk · 中相对风险',high:'Higher relative risk · 高相对风险'}[b]:'No approved fixed stratum · 无对应界值';ke('krRank').dataset.tone=b==='high'?'red':b==='middle'?'amber':b==='low'?'low':'neutral';ke('krReference').textContent=b?`KNHANES 2022–2023 (n=8,243; overlaps training). P60=${(100*KR_CUTOFF.P60).toFixed(4)}%, P80=${(100*KR_CUTOFF.P80).toFixed(4)}%. Not a testing threshold. Lower relative risk does not mean testing is unnecessary.`:'S7/S10 native probability only; no approved fixed bands. S5 cutoffs do not apply.';}catch(err){if(seq===krEpoch)ke('krError').textContent=err.message;}finally{if(seq===krEpoch)ke('krCalculate').disabled=false;}};
const originalKrReset=krReset; // Always clear data attributes and reference display along with the result.
krReset=function(){originalKrReset();delete ke('krProb').dataset.raw;ke('krReference').textContent=ke('krModel').value==='S5_KR'?'S5 only: KNHANES 2022–2023 weighted reference (n=8,243; overlaps model training). Not a diagnostic or testing threshold.':'S7/S10 native probability only; no approved fixed bands.';};
krRender();document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>{if(b.dataset.tab!=='korea')krReset()}));
'''

def build(old,thresholds):
    import json
    def one(s,a,b):
        if s.count(a)!=1:raise RuntimeError('Unexpected historical HTML structure: '+a[:60])
        return s.replace(a,b,1)
    old=one(old,'</nav>','<button data-tab="korea" aria-selected="false">05 Korea · 韩国模型</button></nav>')
    old=one(old,'</main>',PANEL+'</main>')
    old=one(old,'Concurrent HbA1c ≥ 5.7% · US frozen models','Concurrent HbA1c ≥ 5.7% · US / Korean frozen models')
    old=one(old,'输入不会被本网页传输或保存；不可用于替代临床判断。','US inputs stay in browser; Korean hypothetical inputs go only to the local loopback inference process and are not saved. 不对外传输；不可用于替代临床判断。')
    # All existing US code remains untouched; only add a separate Korean script inside the same script block.
    js=SCRIPT.replace('__SPEC__',json.dumps({m:FEATURES[:v[2]] for m,v in METHODS.items()})).replace('__EXAMPLES__',json.dumps(fixtures())).replace('__THRESHOLDS__',json.dumps({k:thresholds[k] for k in ('P60','P80')}))
    return one(old,'</script></body></html>',js+'\n</script></body></html>')
