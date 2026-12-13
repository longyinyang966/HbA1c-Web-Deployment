#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage12 — Korean foldwise preprocessing & 30-method scientific protocol.

Formal 2026-11-16 protocol. Stage12 is a PREPARATION stage, not the M01–M30
candidate fit stage (Stage13–15). Only frozen KR2022–2023 development I10
participants are accessed. Never read KR2024 participant or label records.

Commands: selftest, run, audit, freeze. Outputs are append-only and hashed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL = '2026-11-16'
RUN09 = 'Stage09_20261116T080947_596931Z'
RUN10 = 'Stage10_20261116T083038_296643Z'
RUN11 = 'Stage11_20261116T085707_571330Z'
ST11 = 'Stage 11_Korea_Development_PSU_Grouped_Nested_CV_and_Precision.py'
ROOT_SCRIPTS = Path('13_Code_and_Environment/11_Pipeline_Execution/stages')
BASE = Path('05_Modeling_and_Validation/01_Korea_Experiments')
QC = Path('14_Quality_Control_and_Audit/Stage12/Approvals')
RUN_RE = re.compile(r'Stage12_\d{8}T\d{6}_\d{6}Z')
FEATURES = ['I5_age_years', 'I5_female', 'I5_bmi_kg_m2', 'I5_waist_cm',
            'I5_current_smoker', 'I7_education_3level', 'I7_hypertension_history',
            'I10_sbp_mmHg', 'I10_dbp_mmHg', 'I10_sedentary_min_day']
SETS = {'I5': FEATURES[:5], 'I7': FEATURES[:7], 'I10': FEATURES[:10]}
BINARY = {'I5_female', 'I5_current_smoker', 'I7_hypertension_history'}
EDU = 'I7_education_3level'
METHODS = [
    ('Logistic Regression', '统计/可解释', 2, 'sklearn'),
    ('Ridge Logistic', '统计/可解释', 2, 'sklearn'),
    ('Elastic Net Logistic', '统计/可解释', 2, 'sklearn'),
    ('RCS-LR', '统计/可解释', 1, 'sklearn'),
    ('GAM', '统计/可解释', 2, 'pygam'),
    ('EBM', '统计/可解释', 2, 'interpret'),
    ('CART', '树与Bagging', 2, 'sklearn'),
    ('Bagging', '树与Bagging', 2, 'sklearn'),
    ('Random Forest', '树与Bagging', 2, 'sklearn'),
    ('Extra Trees', '树与Bagging', 2, 'sklearn'),
    ('AdaBoost', 'Boosting', 2, 'sklearn'),
    ('HistGradientBoosting', 'Boosting', 2, 'sklearn'),
    ('XGBoost', 'Boosting', 2, 'xgboost'),
    ('LightGBM', 'Boosting', 1, 'lightgbm'),
    ('CatBoost', 'Boosting', 2, 'catboost'),
    ('NGBoost', 'Boosting', 2, 'ngboost'),
    ('Linear SVM', '其他', 2, 'sklearn'),
    ('RBF SVM', '其他', 2, 'sklearn'),
    ('KNN', '其他', 2, 'sklearn'),
    ('LDA', '其他', 2, 'sklearn'),
    ('Small MLP', '神经网络', 3, 'sklearn'),
    ('RealMLP', '神经网络', 3, 'realmlp'),
    ('TabM', '神经网络', 3, 'tabm'),
    ('FT-Transformer', '神经网络', 3, 'rtdl'),
    ('LASSO Logistic Regression (L1)', '统计/可解释', 2, 'sklearn'),
    ('Gaussian Naive Bayes (weighted)', '经典概率模型', 2, 'sklearn'),
    ('Shrinkage QDA (weighted covariance)', '经典判别模型', 2, 'CUSTOM_WEIGHTED_QDA'),
    ('TabR', '神经网络/表格深度学习', 3, 'tabr'),
    ('AutoGluon (AutoML)', 'AutoML', 3, 'autogluon'),
    ('FLAML (AutoML)', 'AutoML', 3, 'flaml'),
]


def need(ok, why):
    if not ok:
        raise RuntimeError('STAGE12_STOP: ' + str(why))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def json_read(path):
    need(Path(path).is_file(), 'Missing: ' + str(path))
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_write(path, content):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(content, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write('\n')


def csv_write(path, rows, fieldnames=None):
    need(rows or fieldnames, 'Cannot write empty table without schema')
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csv_read(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def relative(root, path):
    p = Path(path).resolve()
    need(p.is_relative_to(root.resolve()), 'Unsafe path: ' + str(path))
    return p.relative_to(root.resolve()).as_posix()


def module_from_path(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    need(spec is not None and spec.loader is not None, 'Cannot load signed Stage11')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def upstream(root):
    """Stage11 independent audit + signed approval + append-only name amendment."""
    script11 = root / ROOT_SCRIPTS / ST11
    need(script11.is_file(), 'Stage11 signed source missing')
    m = module_from_path(script11, 'stage11_preapproved_v20261116')
    stage11, manifest11, gate11 = m.audit_stage(root, RUN11, RUN10)
    approval = (root / '14_Quality_Control_and_Audit/Stage11/Approvals' / RUN11 /
                'Stage11_Scientific_Freeze_APPROVED.json')
    a = json_read(approval)
    need(a.get('status') == 'STAGE11_CV_AND_PRECISION_PROTOCOL_FREEZE_WITH_LIMITS_PASS'
         and a.get('run_id') == RUN11 and a.get('protocol_date') == PROTOCOL,
         'Stage11 approval invalid')
    need(a.get('stage11_code_sha256') == sha(script11) and
         a.get('stage11_manifest_sha256') == sha(stage11 / 'Stage11_Manifest.json') and
         a.get('stage11_output_sha256') == manifest11.get('output_sha256'),
         'Stage11 approval code/manifest/output SHA mismatch')
    need(float(a.get('delta_MC_absolute_Brier', float('nan'))) == 0.005 and
         float(a.get('acceptable_CI95_total_width', float('nan'))) == 0.010 and
         a.get('primary_estimand') == 'Delta5_to_10_B5_minus_B10',
         'Stage11 approved scientific thresholds or main estimand changed')
    correction = (root / '15_Revision_Records/Stage11_Approver_Name_Correction' /
                  (RUN11 + '_Approver_Name_Correction.json'))
    c = json_read(correction)
    need(c.get('original_approval_sha256') == sha(approval) and
         c.get('run_id') == RUN11 and
         c.get('corrected_approver_name') == 'Yang Longyin' and
         c.get('scientific_parameters_changed') is False,
         'Append-only approver name correction missing/mismatched')
    need(gate11.get('kr2024_outcome_access') is False and
         manifest11.get('holdout_2024_outcomes_accessed') is False,
         'Stage11 holdout access contract broken')
    source = root / '04_Analysis_Ready_Data' / RUN10 / 'Development/KNHANES_DEVELOPMENT_I10_COMMON.parquet'
    need(source.is_file(), 'Frozen Korean development data missing')
    need(manifest11['input_sha256'].get(relative(root, source)) == sha(source),
         'Frozen Korean development file digest changed')
    # Only Korean development features; NO holdout or temporal evaluation files.
    columns = ['period', 'participant_id', 'development_weight', *FEATURES]
    data = pd.read_parquet(source, columns=columns)
    need(len(data) == 8243, 'Korean development I10 sample must have 8243 rows')
    data['period'] = data['period'].astype(str)
    data['participant_id'] = data['participant_id'].astype('string')
    need(data.groupby('period').size().to_dict() == {'2022': 3874, '2023': 4369}
         and data.participant_id.notna().all() and
         not data.duplicated(['period', 'participant_id']).any(),
         'Korean development IDs/year counts differ')
    data['development_weight'] = pd.to_numeric(data['development_weight'], errors='coerce')
    need(np.isfinite(data.development_weight.to_numpy(float)).all() and
         (data.development_weight > 0).all(), 'Invalid development weight')
    out = pd.read_csv(stage11 / 'KR_CV_Splits.csv',
                      dtype={'period': str, 'participant_id': 'string', 'group_key': str})
    inn = pd.read_csv(stage11 / 'KR_Inner_CV_Splits.csv',
                      dtype={'period': str, 'participant_id': 'string', 'group_key': str})
    key = ['period', 'participant_id']
    need(len(out) == 8243 and len(inn) == 32972 and
         not out.duplicated(key).any() and set(out.outer_fold) == set(range(5)),
         'Stage11 signed folds size/uniqueness invalid')
    data = data.merge(out[key+['group_key', 'outer_fold']], on=key,
                      how='left', validate='one_to_one', indicator=True, sort=False)
    need(data['_merge'].eq('both').all(), 'Stage11 fold join incomplete')
    data = data.drop(columns='_merge')
    need(data.groupby('group_key').outer_fold.nunique().eq(1).all(),
         'Stage11 outer PSU-group leakage')
    data = data.sort_values(key, kind='mergesort').reset_index(drop=True)
    inner = reconstruct_parent(inn, out)
    inputs = [script11, approval, correction, stage11/'Stage11_Manifest.json',
              stage11/'Stage11_Scientific_Gate.json',
              stage11/'KR_CV_Splits.csv', stage11/'KR_Inner_CV_Splits.csv', source]
    return data, inner, inputs, a


def reconstruct_parent(inner, outer):
    """Stage11 inner file appended 5 parent-outer blocks without a parent label."""
    key = ['period', 'participant_id']
    parent_parts = []
    idx = 0
    expected_ids = set(map(tuple, outer[key].astype(str).to_numpy()))
    for parent in range(5):
        expected = outer.loc[outer.outer_fold.ne(parent), key+['outer_fold', 'group_key']]
        n = len(expected)
        block = inner.iloc[idx:idx+n].copy()
        idx += n
        need(len(block) == n and not block.duplicated(key).any(),
             'Inner block length or duplicate participants')
        need(set(map(tuple, block[key].astype(str).to_numpy())) ==
             set(map(tuple, expected[key].astype(str).to_numpy())),
             'Signed Stage11 inner block does not match parent training roster')
        matched = block.merge(expected, on=key, suffixes=('', '_outer_ref'),
                              validate='one_to_one')
        need(len(matched) == n and
             matched['outer_fold'].astype(int).equals(matched['outer_fold_outer_ref'].astype(int)) and
             matched['group_key'].astype(str).equals(matched['group_key_outer_ref'].astype(str)),
             'Stage11 inner block IDs/groups do not match outer fold')
        need(set(block.inner_fold.astype(int)) == {0,1,2} and
             block.groupby('group_key').inner_fold.nunique().eq(1).all() and
             block.outer_fold.ne(parent).all(), 'Stage11 inner group leakage')
        block['parent_outer_fold'] = parent
        parent_parts.append(block)
    need(idx == len(inner) and len(expected_ids) == 8243,
         'Stage11 inner parent reconstruction incomplete')
    combined = pd.concat(parent_parts, ignore_index=True)
    need(len(combined) == 32972 and
         combined.groupby(key).parent_outer_fold.nunique().eq(4).all(),
         'Stage11 parent-outer coverage incorrect')
    return combined


class FoldwiseTransform:
    """Fit on a training fold only. No fit method ever sees validation records."""
    def __init__(self, columns, mode):
        need(mode in {'linear','rcs','native_nan'}, 'Unsupported transform')
        self.columns = list(columns)
        self.mode = mode
        self.stats = {}

    def fit(self, train):
        for col in self.columns:
            a = pd.to_numeric(train[col], errors='coerce').to_numpy(float)
            a[~np.isfinite(a)] = np.nan
            obs = a[np.isfinite(a)]
            need(len(obs)>0, 'All training values missing: '+col)
            if col in BINARY:
                need(set(np.unique(obs)).issubset({0.0,1.0}), 'Invalid binary: '+col)
            if col == EDU:
                need(set(np.unique(obs)).issubset({1.0,2.0,3.0}), 'Invalid education')
            if col in BINARY or col == EDU:
                choices, counts = np.unique(obs, return_counts=True)
                # deterministic smallest category wins any tie
                fill = float(sorted(zip(-counts, choices))[0][1])
            else:
                fill = float(np.median(obs))
            filled = np.where(np.isfinite(a), a, fill)
            s = {'fill': fill, 'mean': float(np.mean(filled)),
                 'sd': max(float(np.std(filled)), 1e-8)}
            if self.mode == 'rcs' and col not in BINARY and col != EDU:
                s['knots'] = np.quantile(obs, [0.05,0.35,0.65,0.95]).tolist()
            self.stats[col] = s
        return self

    def transform(self, frame):
        need(len(self.stats) == len(self.columns), 'Transform before training fit')
        out = {}
        for col in self.columns:
            a = pd.to_numeric(frame[col], errors='coerce').to_numpy(float)
            a[~np.isfinite(a)] = np.nan
            missing = ~np.isfinite(a)
            if self.mode == 'native_nan':
                out[col] = a
                continue
            s = self.stats[col]
            a = np.where(missing, s['fill'], a)
            if col == EDU:
                for cat in [1,2,3]: out[col+'_level'+str(cat)] = (a==cat).astype(float)
            elif col in BINARY:
                out[col] = a
            else:
                out[col] = (a-s['mean'])/s['sd']
                if self.mode == 'rcs':
                    k = np.asarray(s['knots'], dtype=float)
                    if k[-1]-k[0]>1e-10 and k[-1]-k[-2]>1e-10:
                        for j in [0,1]:
                            z, b, e = k[j],k[-2],k[-1]
                            basis = (np.maximum(a-z,0)**3
                                -(e-z)/(e-b)*np.maximum(a-b,0)**3
                                +(b-z)/(e-b)*np.maximum(a-e,0)**3)
                            out[col+'_rcs'+str(j+1)] = basis/(e-k[0])**2
                    else:
                        for j in [1,2]:out[col+'_rcs'+str(j)] = np.zeros(len(a))
            out[col+'_missing'] = missing.astype(float)
        answer = pd.DataFrame(out, index=frame.index)
        if self.mode!='native_nan':
            need(np.isfinite(answer.to_numpy(float)).all(), 'Nonfinite transformed predictors')
        return answer

    def signature(self):
        return json.dumps(self.stats, sort_keys=True)


def fold_proof(data, inner):
    key=['period','participant_id']
    proof=[]
    for parent in range(5):
        train=data.loc[data.outer_fold.ne(parent)]
        valid=data.loc[data.outer_fold.eq(parent)]
        need(len(train)>0 and len(valid)>0 and
             set(train.group_key).isdisjoint(set(valid.group_key)),
             'Outer train/validation PSU-group overlap')
        outer_train = inner[inner.parent_outer_fold.eq(parent)]
        need(len(outer_train)==len(train), 'Inner roster not equal outer training roster')
        train_index=train.set_index(key).index
        splits=[('OUTER',-1,train,valid)]
        for k in range(3):
            ids_fit=outer_train.loc[outer_train.inner_fold.ne(k)].set_index(key).index
            ids_val=outer_train.loc[outer_train.inner_fold.eq(k)].set_index(key).index
            splits.append(('INNER',k,train.loc[train_index.isin(ids_fit)],
                           train.loc[train_index.isin(ids_val)]))
        for scope,inner_fold,tr,va in splits:
            need(len(tr)>0 and len(va)>0 and
                 set(tr.group_key).isdisjoint(set(va.group_key)),
                 'PSU overlap or empty validation split')
            w=tr.development_weight.to_numpy(float)
            normalized=w/w.mean()
            need(np.isfinite(w).all() and (w>0).all() and
                 np.isclose(np.mean(normalized),1,atol=1e-12),
                 'Training weight normalization error')
            for info, columns in SETS.items():
                for mode in ['linear','rcs','native_nan']:
                    f=FoldwiseTransform(columns,mode).fit(tr[columns])
                    signature=f.signature()
                    result=f.transform(va[columns])
                    need(result.shape[0]==len(va) and
                         f.signature()==signature and
                         FoldwiseTransform(columns,mode).fit(tr[columns]).signature()==signature,
                         'Transform reproducibility/check failure')
                    record={'scope':scope,'parent_outer_fold':parent,
                            'inner_fold':inner_fold,'information_set':info,
                            'transform_mode':mode,'train_n':len(tr),'validation_n':len(va),
                            'psu_overlap':0,'fit_used_validation_rows':False,
                            'training_weight_normalization':'MEAN_ONE_WITHIN_FIT_ONLY',
                            'evaluation_weight_replaced_by_training_weight':False,
                            'transformed_columns':result.shape[1],
                            'training_transform_sha256':hashlib.sha256(signature.encode()).hexdigest(),
                            'status':'PASS'}
                    proof.append(record)
    need(len(proof)==5*4*3*3==180, 'Expected 180 preprocessing proofs')
    return proof


def registry():
    need(len(METHODS)==30, 'Exactly 30 methods required')
    result=[]
    for i,(name,family,tier,dependency) in enumerate(METHODS,1):
        method_id=f'M{i:02d}'
        detected = 'CUSTOM_TEST_REQUIRED' if i==27 else 'NOT_TESTED'
        if dependency not in {'CUSTOM_WEIGHTED_QDA'}:
            try: detected='MODULE_DISCOVERABLE' if importlib.util.find_spec(dependency) else 'NOT_DETECTED'
            except (ImportError,ModuleNotFoundError,ValueError): detected='NOT_DETECTED'
        result.append({'method_id':method_id,'official_method_name':name,
                       'family':family,'compute_tier':f'Tier {tier}',
                       'dependency_package':dependency,'dependency_discovery':detected,
                       'licence_acceptance':'PENDING_PRETRAIN_REVIEW',
                       'native_training_sample_weight_support':(
                           'SYNTHETIC_VALIDATED_FOR_M25_M26_M27' if i in {25,26,27} else
                           'MUST_VERIFY_API_AND_ESTIMATOR_IN_REAL_FIT'),
                       'if_no_sample_weight':'PREDECLARED_UNWEIGHTED_PATH_ONLY_WITH_EXPLICIT_STATUS',
                       'no_false_claim_of_weighted_training':True,
                       'probability_output':'REQUIRES_INNER_PSU_FOLD_ELIGIBILITY_AND_CALIBRATION_QC',
                       'candidate_fit_status':'NOT_FITTED_STAGE12',
                       'I5_I7_I10_selection':'EACH_INDEPENDENTLY_BY_ELIGIBLE_OOF_WEIGHTED_BRIER',
                       'eligibility':'PENDING_PRETRAIN_GATE',
                       'fitted_at_stage12':False})
    need([x['method_id'] for x in result]==[f'M{i:02d}' for i in range(1,31)],
         'Official 30 method IDs not contiguous')
    need(result[24]['official_method_name'].startswith('LASSO') and
         result[25]['official_method_name'].startswith('Gaussian') and
         result[26]['official_method_name'].startswith('Shrinkage'),
         'M25–M27 conflict with 2026-11-16 official Appendix A')
    return result


class WeightedShrinkageQDA:
    """Explicit weighted within-class covariance; stable binary probabilities."""
    def __init__(self, shrinkage=0.25, ridge=1e-3):
        need(0<=shrinkage<=1 and ridge>0, 'QDA parameters invalid')
        self.shrinkage=float(shrinkage)
        self.ridge=float(ridge)

    def fit(self,X,y,sample_weight):
        X=np.asarray(X,dtype=float)
        y=np.asarray(y)
        w=np.asarray(sample_weight,dtype=float)
        need(X.ndim==2 and X.shape[1]>0 and len(X)==len(y)==len(w) and
             np.isfinite(X).all() and np.isfinite(w).all() and (w>0).all() and
             set(np.unique(y))=={0,1}, 'Weighted QDA input validation failed')
        self.means_=[];self.covariances_=[];self.chols_=[];self.log_dets_=[]
        total=w.sum();self.priors_=[]
        for cls in [0,1]:
            t=(y==cls);xx=X[t];ww=w[t]
            need(len(xx)>=3,'QDA needs >=3 subjects per class')
            sw=ww.sum();sw2=np.dot(ww,ww)
            denom=sw-sw2/sw
            need(denom>0,'Weighted QDA effective covariance df <=0')
            mu=np.average(xx,axis=0,weights=ww)
            centered=xx-mu
            cov=(centered*ww[:,None]).T@centered/denom
            shrunk=(1-self.shrinkage)*cov+self.shrinkage*np.diag(np.diag(cov))
            ridge_abs=self.ridge*max(float(np.trace(cov)/X.shape[1]), 1e-12)
            shrunk=shrunk+np.eye(X.shape[1])*ridge_abs
            chol=np.linalg.cholesky(shrunk)
            self.means_.append(mu)
            self.covariances_.append(shrunk)
            self.chols_.append(chol)
            self.log_dets_.append(2*np.log(np.diag(chol)).sum())
            self.priors_.append(float(sw/total))
        self.classes_=np.array([0,1]);return self

    def predict_proba(self,X):
        X=np.asarray(X,dtype=float)
        need(X.ndim==2 and np.isfinite(X).all() and
             X.shape[1]==len(self.means_[0]), 'Bad QDA predict input')
        scores=[]
        for k in [0,1]:
            z=np.linalg.solve(self.chols_[k],(X-self.means_[k]).T)
            log_pdf=-0.5*(np.sum(z*z,axis=0)+self.log_dets_[k]
                          +X.shape[1]*math.log(2*math.pi))
            scores.append(log_pdf+math.log(self.priors_[k]))
        a=np.stack(scores,axis=1)
        e=np.exp(a-a.max(axis=1,keepdims=True))
        return e/e.sum(axis=1,keepdims=True)


def deterministic_fixture():
    rng=np.random.default_rng(20261116)
    X=rng.normal(size=(96,5))
    X[:,4]=0.97*X[:,0]+0.03*X[:,2]+rng.normal(size=len(X))*1e-7
    y=((0.85*X[:,0]-0.55*X[:,1]+0.33*X[:,2]+rng.normal(size=len(X))*.5)>0).astype(int)
    w=np.exp(np.clip(0.65*X[:,0]+0.17*X[:,1],-1.5,1.5))
    return X,y,w


def numeric_tests():
    """M25/26/27 tests use deterministic SYNTHETIC records, never study labels."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.exceptions import ConvergenceWarning
    X,y,w=deterministic_fixture()
    checks=[]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        m=LogisticRegression(penalty='l1',solver='liblinear',C=.1,
                             max_iter=10000,tol=1e-7,random_state=20261116)
        m.fit(X[:80],y[:80],sample_weight=w[:80]);p=m.predict_proba(X[80:])[:,1]
    need(not any(issubclass(z.category,ConvergenceWarning) for z in seen),
         'M25 convergence warning')
    unweighted=LogisticRegression(penalty='l1',solver='liblinear',C=.1,
                                  max_iter=10000,tol=1e-7,random_state=20261116).fit(X[:80],y[:80])
    need(np.max(np.abs(unweighted.coef_-m.coef_))>1e-5,
         'M25 actual sample_weight effect not detected')
    need(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and
         np.sum(np.abs(m.coef_)<1e-8)>=1, 'M25 L1 sparse/probability check failed')
    checks.append({'id':'M25','test':'WEIGHTED_L1_CONVERGENCE_SPARSITY_PROBABILITY',
                   'passed':True,'max_absolute_error':0.0,'details':'Synthetic-only L1 liblinear convergence and sparse coefficients'})

    g=GaussianNB(var_smoothing=1e-9).fit(X[:80],y[:80],sample_weight=w[:80])
    gm=np.stack([np.average(X[:80][y[:80]==c],axis=0,weights=w[:80][y[:80]==c]) for c in [0,1]])
    gv=np.stack([np.average((X[:80][y[:80]==c]-gm[c])**2,axis=0,
                           weights=w[:80][y[:80]==c]) for c in [0,1]])
    err=max(float(np.max(np.abs(g.theta_-gm))),
            float(np.max(np.abs(g.var_-(gv+g.epsilon_)))))
    need(err<1e-10 and np.isfinite(g.predict_proba(X[80:])).all(),
         'M26 weighted mean/variance/probability test failed')
    checks.append({'id':'M26','test':'WEIGHTED_CLASS_MEANS_VARIANCES_AND_PROBABILITY',
                   'passed':True,'max_absolute_error':err,'details':'Independent weighted moments versus sklearn GaussianNB'})

    q=WeightedShrinkageQDA(shrinkage=.25,ridge=.001).fit(X[:80],y[:80],w[:80])
    pr=q.predict_proba(X[80:])[:,1]
    need(np.isfinite(pr).all() and np.all((pr>=0)&(pr<=1)) and
         all(np.min(np.linalg.eigvalsh(c))>0 for c in q.covariances_),
         'M27 positive definite/probability test failed')
    qr=WeightedShrinkageQDA(shrinkage=.25,ridge=.001).fit(
        X[:80][::-1],y[:80][::-1],w[:80][::-1])
    diff=float(np.max(np.abs(qr.predict_proba(X[80:])[:,1]-pr)))
    need(diff<1e-9, 'M27 row order invariance failed')
    checks.append({'id':'M27','test':'WEIGHTED_SHRINKAGE_QDA_PD_AND_ORDER_STABILITY',
                   'passed':True,'max_absolute_error':diff,'details':'Synthetic collinear features; weighted class moments/Cholesky'})
    return checks, X, y, w, pr


R_REFERENCE = r'''args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 2L) stop('Expected input, output paths')
d <- read.csv(args[1], check.names=FALSE)
cols <- paste0('x',seq_len(5))
X <- as.matrix(d[,cols]); y <- as.integer(d$y); w <- as.numeric(d$w)
train <- seq_len(80); idx <- 81:96
shrink <- 0.25; ridge <- 0.001
means <- list(); covs <- list(); priors <- numeric(2)
for (cl in 0:1) {
 k <- train[y[train]==cl]
 xx <- X[k,,drop=FALSE]; ww <- w[k]
 sw <- sum(ww); ww2 <- sum(ww^2)
 mu <- colSums(xx*ww)/sw
 xc <- sweep(xx,2,mu)
 cov <- crossprod(xc*sqrt(ww))/ (sw-ww2/sw)
 mixed <- (1-shrink)*cov + shrink*diag(diag(cov),ncol(X))
 ridge_abs <- ridge*max(sum(diag(cov))/ncol(X),1e-12)
 mixed <- mixed+diag(ridge_abs,ncol(X))
 means[[cl+1]] <- mu;covs[[cl+1]] <- mixed
 priors[cl+1] <- sw/sum(w[train])
}
scores <- matrix(NA_real_,nrow=length(idx),ncol=2)
for (cl in 0:1) {
 C <- covs[[cl+1]]; mu <- means[[cl+1]]
 xc <- sweep(X[idx,,drop=FALSE],2,mu)
 quad <- rowSums((xc%*%solve(C))*xc)
 ld <- as.numeric(determinant(C,logarithm=TRUE)$modulus)
 scores[,cl+1] <- log(priors[cl+1])-0.5*(quad+ld+ncol(X)*log(2*pi))
}
e <- exp(scores-apply(scores,1,max)); probs <- e/rowSums(e)
write.csv(data.frame(row=idx,p1=probs[,2]),args[2],row.names=FALSE,quote=FALSE)
'''


def r_check(output, X, y, w, target, require_r=True):
    rscript=shutil.which('Rscript')
    if not rscript:
        need(not require_r, 'Rscript unavailable; M27 independent R reference required before Stage12 freeze')
        return {'reference':'Rscript','status':'SKIPPED_R_NOT_INSTALLED',
                'max_absolute_probability_error':None}
    source=output/'M27_Synthetic_Reference_Input.csv'
    script=output/'M27_Independent_R_Reference.R'
    dest=output/'M27_R_Reference_Results.csv'
    csv_write(source,[{'x'+str(j+1):float(X[i,j]) for j in range(5)} |
                      {'y':int(y[i]),'w':float(w[i])} for i in range(len(X))])
    with script.open('x',encoding='utf-8') as f:f.write(R_REFERENCE)
    p=subprocess.run([rscript,str(script),str(source),str(dest)],
                     capture_output=True,text=True,timeout=120)
    need(p.returncode==0 and dest.is_file(), 'M27 independent R reference failed: '+p.stderr[-2000:])
    r=pd.read_csv(dest)
    need(len(r)==16 and list(r.columns)==['row','p1'], 'M27 R reference output invalid')
    error=float(np.max(np.abs(r.p1.to_numpy(float)-target)))
    need(np.isfinite(error) and error<1e-8, 'M27 R/Python weighted QDA mismatch')
    return {'reference':'Rscript','status':'R_WEIGHTED_QDA_NUMERIC_REFERENCE_PASS',
            'max_absolute_probability_error':error,
            'test_records':16,'data':'DETERMINISTIC_SYNTHETIC_ONLY'}



def weight_matrix(methods):
    """Do not conflate API documentation, synthetic execution, and actual fits."""
    return [dict(
        method_id=m['method_id'], method_name=m['official_method_name'],
        model_dependency=m['dependency_package'],
        native_train_sample_weight_API=(
            'SYNTHETIC_FIT_VERIFIED' if m['method_id'] in {'M25','M26'} else
            'CUSTOM_WEIGHTED_CLASS_MOMENTS_VERIFIED_ON_SYNTHETIC' if m['method_id']=='M27' else
            'NOT_VERIFIED_FOR_THIS_ESTIMATOR'),
        training_weight_applied_to_KNHANES_model=False,
        training_weight_policy='USE_MEAN_ONE_FIT_FOLD_DEVELOPMENT_WEIGHT_WHERE_SUPPORTED',
        unweighted_training_path='EXPLICITLY_LABEL_ONLY_IF_PREDECLARED_AND_ELIGIBLE',
        external_survey_design_weight='SIGNED_STAGE09_STAGE10_EVALUATION_WEIGHT_ONLY',
        score='FULL_PRECISION_DESIGN_WEIGHTED_OUTER_OOF_BRIER',
        PSU_strata_not_native_sample_weight=True,
        inner_PSU_calibration_required='WHEN_PREDECLARED_AND_SUPPORTED',
        licence_status='PENDING_PRETRAIN_REVIEW',
        confidence='API_OR_REAL_KNHANES_FIT_NOT_CLAIMED',
    ) for m in methods]


def protocols():
    selection={'protocol_date':PROTOCOL,'sample':'KR2022_2023_I10_COMMON_8243',
        'information_sets':list(SETS), 'model_ids':[f'M{i:02d}' for i in range(1,31)],
        'planned_candidates':90, 'stage12_models_fit_on_real_data':0,
        'psu_outer_folds':5,'psu_inner_folds':3,
        'score':'SUM(EVALUATION_DESIGN_WEIGHT*(Y-P)^2)/SUM(EVALUATION_DESIGN_WEIGHT)',
        'scoring_precision':'FULL_FLOAT64_NO_PRE_ROUNDING',
        'selection':'INDEPENDENT_S5_S7_S10_WITHIN_COUNTRY_AND_INFORMATION_SET',
        'tie_rule':'NUMERICAL_EQUIVALENCE_TOLERANCE_1E-12_THEN_SMALLER_ABSOLUTE_CALIBRATION_IN_THE_LARGE_THEN_MODEL_ID',
        'tie_absolute_brier_tolerance':1e-12,
        'oof_requirement':'ALL_ELIGIBLE_OUTER_FOLD_PREDICTIONS_EXACTLY_ONCE_PER_PERSON',
        'probability_requirement':'FINITE_IN_0_1_WITH_INNER_FOLD_CALIBRATION_IF_REQUIRED',
        'model_failure_policy':'RECORD_ERROR_NO_POSTHOC_REMOVAL_OR_REPLACEMENT',
        'eligibility_policy':'CHECK_DEPENDENCY_LICENSE_TRAINING_WEIGHT_PATH_AND_PROBABILITY_BEFORE_STAGE13',
        'fallback_for_no_training_weights':'UNWEIGHTED_TRAINING_EXPLICITLY_LOGGED; WEIGHTED_OOF_RANKING_UNCHANGED',
        'training_weight':'DEVELOPMENT_WEIGHT_NORMALIZED_TO_MEAN_ONE_INSIDE_FIT_FOLD_ONLY',
        'scoring_weight':'FROZEN_LEGAL_EVALUATION_DESIGN_WEIGHT_NOT_TRAINING_NORMALIZED_WEIGHT',
        'strata_psu_role':'PSU_FOR_GROUPING_AND_SURVEY_INFERENCE; NOT_NATIVE_SAMPLE_WEIGHT_API',
        'calibration':'FIT_ONLY_INSIDE_INNER_TRAINING_SPLITS; NO_OUTER_VALIDATION_LABELS_FOR_CALIBRATOR',
        'kr2024_outcome_access':False,'i9_role':'SENSITIVITY_ONLY_AFTER_I10_CHAMPION_FREEZE_STAGE17'}
    hyper={'protocol_stage':'SPECIFICATION_ONLY',
       'M01_M03_M25':{'family':'linear logistic','penalty':['none','l2','elasticnet','l1'],
                      'C_grid':[0.01,0.1,1.0,10.0],'fit_on_training_psu_folds_only':True},
       'M04':{'family':'RCS_LR','basis':'training_only_quantile_knots_5_35_65_95',
              'C_grid':[0.1,1,10]},
       'M14':{'family':'LightGBM','n_estimators':[200,400],
              'num_leaves':[7,15,31],'min_child_samples':[20,50],
              'learning_rate':0.05,'outer_early_stopping':False},
       'M25':{'penalty':'l1','solver':'liblinear','C_grid':[0.01,0.1,1.0,10.0],
              'max_iter':3000,'probability':'predict_proba','synthetic_test_C':0.1},
       'M26':{'variance_model':'weighted_class_mean_and_variance','var_smoothing_grid':[1e-12,1e-9,1e-6],
              'categorical_inputs':'training_only_education_one_hot_and_binary_indicators',
              'probability':'predict_proba'},
       'M27':{'weight_covariance_denominator':'sum_w - sum_w2/sum_w',
              'shrinkage_grid':[0.0,0.25,0.5,0.75,1.0],
              'ridge_grid':[0.0001,0.001,0.01],
              'ridge_scale':'max(trace(unshrunk_cov)/n_features,1e-12)',
              'covariance':'(1-shrinkage)*weighted_cov+shrinkage*diag(diag(weighted_cov))+ridge*scale*I',
              'probability':'stable_Cholesky_Gaussian_log_density_and_weighted_class_priors',
              'independent_reference':'Rscript_base_R_weighted_covariance_and_probabilities'},
       'other_algorithms':'SEARCH_SPACE_DEPENDENCY_AND_LICENSE_REVIEW_BEFORE_STAGE13; NEVER_INVENT_COMPLETED_FIT',
       'budget':{'Tier_1':'predefined_core_reference_runs','Tier_2':'bounded_inner_CV_search',
                 'Tier_3':'bounded_resources_and_failure_logging_required',
                 'hardware':'log_CPU_GPU_RAM_warmup_latency_and_peak_RSS',
                 'latency_protocol_only':True}}
    transform={'information_sets':SETS,'methods':['linear','rcs','native_nan'],
        'fit_scope':'ONLY_RELEVANT_TRAINING_PSU_GROUPS',
        'missing_imputation':'CONTINUOUS_TRAINING_MEDIAN_CATEGORICAL_TRAINING_MODE',
        'education':'TRAINING_VALIDATED_1_2_3_THEN_FIXED_THREE_LEVEL_DUMMIES',
        'continuous':'TRAINING_MEAN_AND_STANDARD_DEVIATION',
        'rcs_knots':'TRAINING_ONLY_QUANTILES_0.05_0.35_0.65_0.95',
        'native_nan':'ONLY_FOR_ESTIMATORS_WITH_DOCUMENTED_NATIVE_MISSING_SUPPORT',
        'indicator':'MISSINGNESS_INDICATORS_FOR_IMPUTED_MODES',
        'training_weight_mean_one_inside_fold':True,
        'never_impute_using_validation_or_holdout':True}
    compute={'status':'PROTOCOL_ONLY_NOT_MEASURED',
       'single_record':{'warmup':10,'repetitions':100,'report':['p50_ms','p95_ms']},
       'batch_1000':{'warmup':3,'repetitions':20,'report':['total_ms','throughput']},
       'report':['CPU','GPU','RAM','python','package_versions','model_bytes','peak_RSS_MB',
                 'model_load_ms','failure_reason','train_weight_supported','seed'],
       'not_used_for_hindsight_champion_selection':True}
    return selection,hyper,transform,compute


def output_report():
    return '''# Stage12 — 韩国30算法注册与折内处理审计（2026-11-16）\n\n本阶段仅使用已冻结的韩国2022–2023 I10共同开发样本8243人。Stage11的5外层×3内层PSU组折保持不变；对外层5折与相应内层15折的I5/I7/I10×3种预处理进行180项训练折专属核验。\n\n## 算法身份与验证边界\n\nM01–M30依照2026-11-16正式附录A登记；M25为LASSO Logistic，M26为加权GaussianNB，M27为自定义加权Shrinkage QDA。旧版TabPFN/TabICL/TabDPT的M25–27编号被废弃，不得混入正式注册。注册并不表示30模型已经在开发期拟合、拥有许可证或完成OOF验证。\n\n## 权重与概率资格\n\n训练折权重可以规范化为均值1，但与调查设计的评价/推断权重不是一回事。所有合格候选的外层OOF统一使用合法设计加权Brier排序。支持不加权训练的候选必须显式声明不加权训练路径，不能标记成sample_weight已执行。概率校准及任何超参数选择都必须使用外层训练数据内的PSU分组内层折，不能用外层验证标签或KR2024。\n\n## A/B/C层边界\n\nA层不是M04与M14之间的二选一：韩国I5/I7/I10将分别在合格M01–M30算法池选出S5/S7/S10。主要确认性比较是冻结策略在KR2024同人I10共同评价总体的Brier(S5)−Brier(S10)，两项分段比较另计。I9仅按已选I10冠军算法在Stage17补充训练与冻结，不作为第四个30算法竞赛。\n\n## 限制\n\nStage12的M25–M27数值测试使用确定性合成数据，仅验证实现的加权、稳定性、数值与概率能力；不是实际KNHANES模型拟合、校准质量证明或论文性能结果。M27的独立R参考验证必须实际运行PASS。其它算法的依赖、许可证、权重API、搜索空间、概率资格须在Stage13–15各训练任务开始前逐项核对、失败照实记录。计算延迟为待执行测量协议，不是已经测得的速度。没有访问韩国2024记录/结局。Stage11已批准δ_MC=0.005与CI总宽度=0.010均为研究特定假设和解释参照。\n'''


def new_run(root,require_r=True):
    data,inner,inputs,approval11=upstream(root)
    proofs=fold_proof(data,inner)
    methods=registry()
    tests,X,y,w,prob=numeric_tests()
    need(shutil.which('Rscript') is not None,
         'Rscript is required for independent M27 numerical validation before run')
    runid=datetime.now(timezone.utc).strftime('Stage12_%Y%m%dT%H%M%S_%fZ')
    dest=root/BASE/runid
    dest.mkdir(parents=True,exist_ok=False)
    csv_write(dest/'KR_Inner_CV_Folds_With_Parent_Outer.csv',inner.to_dict(orient='records'))
    csv_write(dest/'Foldwise_Preprocessing_Audit_180.csv',proofs)
    csv_write(dest/'KR_Model_Registry.csv',methods)
    csv_write(dest/'Train_vs_Evaluation_Weight_Eligibility.csv',weight_matrix(methods))
    csv_write(dest/'M25_M27_Synthetic_Numeric_Tests.csv',tests)
    r=r_check(dest,X,y,w,prob,require_r)
    json_write(dest/'M27_Independent_R_Check.json',r)
    select,hyper,transform,compute=protocols()
    json_write(dest/'KR_Selection_and_Calibration_Protocol.json',select)
    json_write(dest/'KR_Hyperparameter_Protocol.json',hyper)
    json_write(dest/'KR_Foldwise_Preprocessing_Contract.json',transform)
    json_write(dest/'KR_Computing_Budget_and_Latency_Protocol.json',compute)
    (dest/'Stage12_Methodological_Report.md').write_text(output_report(),encoding='utf-8')
    scientific={'stage':'Stage12','run_id':runid,'protocol_date':PROTOCOL,
       'stage11_signed_run':RUN11,'stage11_delta_MC':0.005,
       'stage11_CI95_width':0.01,'stage11_approver_recorded_name':'Yaongyin',
       'stage11_corrected_approver_name':'Yang Longyin',
       'model_registry_count':30,'foldwise_preprocessing_checks':180,
       'shared_psu_outer':5,'psu_inner':3,'candidate_models_fit_on_real_data':0,
       'M25_M27_synthetic_numeric_test_status':'PASS',
       'M27_R_reference_status':r['status'],
       'noncore_dependency_licence_and_weight_qc':'PENDING_PRETRAIN_VERIFICATION',
       'korea_2024_participant_access':False,'korea_2024_outcome_access':False,
       'primary_estimand':'Delta5_to_10_B5_minus_B10',
       'no_legacy_M25_M27_TabPFN_TabICL_TabDPT':True,
       'science_status':('METHOD_REGISTRY_AND_PREPROCESSING_PASS_PENDING_EXPLICIT_FREEZE'
                         if r['status']=='R_WEIGHTED_QDA_NUMERIC_REFERENCE_PASS'
                         else 'BLOCKED_PENDING_R_REFERENCE')}
    json_write(dest/'Stage12_Scientific_Gate.json',scientific)
    manifest={'stage':'Stage12','protocol_date':PROTOCOL,'run_id':runid,
       'created_utc':datetime.now(timezone.utc).isoformat(),
       'stage11_signed_run':RUN11,'stage12_code_sha256':sha(Path(__file__).resolve()),
       'input_sha256':{relative(root,p):sha(p) for p in inputs},
       'output_sha256':{relative(root,p):sha(p) for p in sorted(dest.iterdir())
                        if p.is_file() and p.name!='Stage12_Manifest.json'},
       'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,
       'platform':platform.platform(),'KR2024_outcomes_accessed':False}
    json_write(dest/'Stage12_Manifest.json',manifest)
    print('STAGE12_RUN_COMPLETE | official M01-M30 | I5/I7/I10 | KR development n=8243')
    print('Stage11 parent outer reconstruction: 32972/32972 PASS')
    print('PSU foldwise preprocessing: 180/180 PASS')
    print('M25-M27 synthetic numerical tests: PASS | M27 independent R:',r['status'])
    print('KR2024 participants/outcomes accessed: NONE | real candidate models fitted: 0')
    print('Scientific status:',scientific['science_status'])
    print('Run directory:',dest)
    return dest


def selected_run(root, runid):
    need(runid and RUN_RE.fullmatch(runid), 'Specify exact Stage12 --run-id')
    base=(root/BASE).resolve();r=(base/runid).resolve()
    need(r.parent==base and r.is_dir(), 'Stage12 run not found or unsafe path')
    return r


def audit(root,runid):
    data,inner,inputs,_=upstream(root)
    run=selected_run(root,runid)
    m=json_read(run/'Stage12_Manifest.json')
    g=json_read(run/'Stage12_Scientific_Gate.json')
    need(m.get('run_id')==g.get('run_id')==run.name and
         m.get('stage11_signed_run')==RUN11 and
         m.get('stage12_code_sha256')==sha(Path(__file__).resolve()),
         'Stage12 code/run/lineage mismatch')
    for group in ['input_sha256','output_sha256']:
        for p,digest in m[group].items():
            full=(root/p).resolve()
            need(full.is_relative_to(root) and full.is_file() and sha(full)==digest,
                 group+' file digest mismatch: '+p)
    output_inner=pd.read_csv(run/'KR_Inner_CV_Folds_With_Parent_Outer.csv',
                             dtype={'period':str,'participant_id':'string','group_key':str})
    cols=['period','participant_id','group_key','outer_fold','inner_fold','parent_outer_fold']
    need(len(output_inner)==32972 and
         output_inner[cols].astype(str).equals(inner[cols].astype(str)),
         'Stage11 signed inner folds changed')
    expect_proof=fold_proof(data,inner)
    logged=csv_read(run/'Foldwise_Preprocessing_Audit_180.csv')
    need(len(logged)==180 and
         [str(z['training_transform_sha256']) for z in logged]==
         [z['training_transform_sha256'] for z in expect_proof] and
         all(z['status']=='PASS' and z['fit_used_validation_rows']=='False' for z in logged),
         'Stage12 foldwise preprocessing independent reproducibility failed')
    required_registry = registry()
    need(csv_read(run/'KR_Model_Registry.csv') ==
         [{k:str(v) for k,v in row.items()} for row in required_registry],
         'Official M01–M30 algorithm registry mismatch')
    need(csv_read(run/'Train_vs_Evaluation_Weight_Eligibility.csv') ==
         [{k:str(v) for k,v in row.items()} for row in weight_matrix(required_registry)],
         'Training weight versus survey design eligibility matrix changed')
    tests,_,_,_,_=numeric_tests()
    stored=csv_read(run/'M25_M27_Synthetic_Numeric_Tests.csv')
    need(len(stored)==3 and [x['id'] for x in stored]==['M25','M26','M27'] and
         all(x['passed']=='True' for x in stored),
         'M25–M27 synthetic numerical tests incomplete')
    r=json_read(run/'M27_Independent_R_Check.json')
    need(r['status']=='R_WEIGHTED_QDA_NUMERIC_REFERENCE_PASS' and
         float(r['max_absolute_probability_error'])<1e-8,
         'M27 real R independent numerical verification required')
    rscript=shutil.which('Rscript')
    need(rscript is not None, 'Rscript needed to repeat independent Stage12 audit')
    with tempfile.TemporaryDirectory(prefix='stage12_R_independent_audit_') as tmp:
        recomputed=Path(tmp)/'recomputed.csv'
        p=subprocess.run([rscript,str(run/'M27_Independent_R_Reference.R'),
                          str(run/'M27_Synthetic_Reference_Input.csv'),str(recomputed)],
                         capture_output=True,text=True,timeout=120)
        need(p.returncode==0 and recomputed.is_file(),
             'M27 independent R re-audit failed: '+p.stderr[-1000:])
        current=pd.read_csv(recomputed)
        frozen=pd.read_csv(run/'M27_R_Reference_Results.csv')
        need(len(current)==16 and list(current.columns)==['row','p1'] and
             list(frozen.columns)==['row','p1'] and
             np.array_equal(current['row'], frozen['row']) and
             np.max(np.abs(current['p1']-frozen['p1']))<1e-8,
             'M27 R cross-language independent re-audit diverges')
    need(g['korea_2024_outcome_access'] is False and
         g['korea_2024_participant_access'] is False and
         g['candidate_models_fit_on_real_data']==0 and
         g['model_registry_count']==30 and g['foldwise_preprocessing_checks']==180 and
         g['primary_estimand']=='Delta5_to_10_B5_minus_B10',
         'Scientific gates invalid')
    select,hyper,transform,compute=protocols()
    need(json_read(run/'KR_Selection_and_Calibration_Protocol.json')==select and
         json_read(run/'KR_Hyperparameter_Protocol.json')==hyper and
         json_read(run/'KR_Foldwise_Preprocessing_Contract.json')==transform and
         json_read(run/'KR_Computing_Budget_and_Latency_Protocol.json')==compute,
         'Stage12 prospective protocol changed')
    need(g['science_status']=='METHOD_REGISTRY_AND_PREPROCESSING_PASS_PENDING_EXPLICIT_FREEZE',
         'Stage12 not eligible for approval')
    print('STAGE12_INDEPENDENT_AUDIT_PASS:',run.name)
    print('Stage11 parent fold comparison: 32972/32972 PASS | preprocessing: 180/180 PASS')
    print('M25–M27 synthetic tests + M27 independent R: PASS')
    print('Official 30-model registry: PASS | KR2024 access: NONE')
    return run,m,g


def freeze(root,runid,approver,accept):
    need(accept and len(approver.strip())>=2, 'Actual researcher approval required')
    run,m,g=audit(root,runid)
    dest=root/QC/run.name/'Stage12_Scientific_Freeze_APPROVED.json'
    need(not dest.exists(), 'Stage12 scientific approval already exists; never overwrite')
    dest.parent.mkdir(parents=True,exist_ok=True)
    json_write(dest,{'stage':'Stage12','run_id':run.name,'status':
        'STAGE12_KR_METHOD_PROTOCOL_FREEZE_WITH_LIMITS_PASS',
        'protocol_date':PROTOCOL,'approved_utc':datetime.now(timezone.utc).isoformat(),
        'approver_declared':approver,'not_digitally_authenticated':True,
        'stage11_signed_run':RUN11,
        'stage12_manifest_sha256':sha(run/'Stage12_Manifest.json'),
        'stage12_code_sha256':sha(Path(__file__).resolve()),
        'stage12_output_sha256':m['output_sha256'],
        'accepted_limitations':['M25–M27 tests synthetic, no real model fits in Stage12',
          'M27 cross-language R numeric check only tests the specified synthetic fixture',
          'Unverified noncore method dependencies/licences/weight APIs require pretraining eligibility checks',
          'No unweighted candidate may be described as weighted fit',
          'Same I10 development cohort/PSU folds for each information set',
          'Clinical delta_MC=0.005 and CI width=0.010 are study-specific approvals, not universal clinical standards',
          'No KR2024 outcome, records, model training or evaluation at Stage12']})
    print('STAGE12_KR_METHOD_PROTOCOL_FREEZE_WITH_LIMITS_PASS')
    print('Approval record:',dest)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['selftest','run','audit','freeze'])
    ap.add_argument('--project-root',default='.')
    ap.add_argument('--run-id')
    ap.add_argument('--approver',default='')
    ap.add_argument('--accept-with-limits',action='store_true')
    args=ap.parse_args()
    if args.action=='selftest':
        tests,_,_,_,_=numeric_tests()
        need(len(tests)==3 and len(registry())==30, 'Selftest failed')
        print('STAGE12_SYNTHETIC_SELFTEST_PASS | official 30-model identities | M25–M27 numerical implementation')
        return
    root=Path(args.project_root).expanduser().resolve()
    need((root/ROOT_SCRIPTS).is_dir(), 'Please execute from project root')
    if args.action=='run':return new_run(root)
    if args.action=='audit':return audit(root,args.run_id)
    freeze(root,args.run_id,args.approver,args.accept_with_limits)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('STAGE12_FAILED | '+str(exc),file=sys.stderr,flush=True)
        sys.exit(2)
