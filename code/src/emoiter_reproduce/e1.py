"""Standalone E1 v2 numerical analysis. Generated from locked source.

+This module accepts only the documented public adapter rows; it does not read
+files, contact services, or know private repository paths.
"""
import hashlib
import json
import math

import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from .e1_methods import (fit_fractional_logit, kruskal_omnibus, partial_rank_correlation, standardized_contrast, standardized_mean, wald_omnibus)

METRICS = {"Negative valence": "Negative_Proportion", "Stress": "Stress_Proportion"}
FACTORS = {"Issue type": "type", "Priority": "priority", "Version count": "Version_Group", "Issue links": "Link_Group"}
CHANGES = {"Description": "No. Change of Description", "Fix version": "No. Change of Fix Versions", "Issue type": "No. Change of Issuetype", "Priority": "No. Change of Priority", "Rank": "No. Change of Rank", "Iteration assignment": "No. Change of Sprint", "Status": "No. Change of Status", "Story points": "No. Change of Story Points"}
ORDERS = {"Issue type": ["Bug", "Improvement", "New Feature", "Sub-task", "Task"], "Priority": ["Blocker", "Critical", "Major", "Minor"], "Version count": ["1", "2-3", "4+"], "Issue links": ["0", "1", "2-3", "4+"]}
THRESHOLDS = (1, 5, 10)
VARIANTS = ("unadjusted", "linear_adjusted", "quadratic_adjusted")

def id_hash(rows): return hashlib.sha256(('\n'.join(f"{r['Project_ID']}:{r['id']}" for r in sorted(rows,key=lambda x:(int(x['Project_ID']),int(x['id']))))+'\n').encode()).hexdigest()

def finite(value):
 if value is None or str(value).strip().upper() in ('','NULL'): return False
 return bool(np.isfinite(float(value)))

def group_row(row):
 v,l=float(row['Total_Version_Count']),float(row['No. Issue Links'])
 if v==0: raise ValueError('unexpected_moodle_version_zero')
 row=dict(row);row['Version_Group']='1' if v<=1 else '2-3' if v<=3 else '4+';row['Link_Group']='0' if l<=0 else '1' if l<=1 else '2-3' if l<=3 else '4+';return row

def validate(rows):
 required={'Project_ID','id','type','priority','Total_Version_Count','No. Issue Links','Emotion_Comment_Count',*METRICS.values(),*CHANGES.values()}
 missing=required-set(rows[0]);
 if missing: raise ValueError(f'missing_columns:{sorted(missing)}')
 identities=[(r['Project_ID'],r['id']) for r in rows]
 if len(rows)!=799 or any(not a or not b for a,b in identities) or len(set(identities))!=len(rows): raise ValueError('raw_identity_contract_failure')
 for r in rows:
  for col in ('Emotion_Comment_Count','Total_Version_Count','No. Issue Links',*CHANGES.values()):
   if not finite(r[col]) or float(r[col])<0 or float(r[col])!=int(float(r[col])): raise ValueError(f'invalid_count:{col}')
  for col in METRICS.values():
   if r[col] not in ('',None) and (not finite(r[col]) or not 0<=float(r[col])<=1): raise ValueError(f'invalid_proportion:{col}')
 return [group_row(r) for r in rows]

def sample(rows,threshold): return sorted([r for r in rows if float(r['Emotion_Comment_Count'])>=threshold],key=lambda r:(int(r['Project_ID']),int(r['id'])))

def unavailable_record(base,reason): return {**base,'status':'unavailable','reason':reason,'p_value':None}

def apply_family(rows,family_id,planned,method):
 if len(rows)!=planned: raise ValueError('planned_family_coverage_mismatch')
 if any(r.get('p_value') is not None and (not finite(r['p_value']) or not 0<=r['p_value']<=1) for r in rows): raise ValueError('invalid_family_p_value')
 values=[1.0 if r.get('p_value') is None else r['p_value'] for r in rows]
 adjusted=multipletests(values,method=method)[1]
 valid=sum(r.get('p_value') is not None for r in rows)
 for r,q in zip(rows,adjusted): r.update(family_id=family_id,family_size_planned=planned,family_size_valid=valid,correction_method=method,q_value=None if r.get('p_value') is None else float(q))

def design(rows,factor,column,variant):
 levels=ORDERS[factor];z=np.log1p([float(r['Emotion_Comment_Count']) for r in rows]);mean,sd=float(z.mean()),float(z.std(ddof=0))
 if sd==0 and variant!='unadjusted': return None,mean,sd,'constant_log_comment_count'
 z=(z-mean)/sd if sd else z
 d=np.asarray([[r[column]==level for level in levels[1:]] for r in rows],float)
 return np.column_stack([np.ones(len(rows)),d]+([z] if variant!='unadjusted' else [])+([z*z] if variant=='quadratic_adjusted' else [])),mean,sd,None

def level_rows(base,levels,fit=None,X=None):
 output=[]
 for i,level in enumerate(levels):
  row={**base,'level':level}
  if fit is None: output.append(unavailable_record(row,base['reason']));continue
  result=standardized_mean(fit,X,i,len(levels));output.append({**row,**result})
 return output

def contrast_rows(base,levels,fit=None,X=None):
 output=[]
 for i,a in enumerate(levels):
  for j,b in enumerate(levels[i+1:],i+1):
   row={**base,'earlier_level':a,'later_level':b}
   output.append({**row,**(standardized_contrast(fit,X,i,j,len(levels)) if fit is not None else unavailable_record({},base['reason']))})
 return output

def rq1(rows,threshold):
 models=[];means=[];contrasts=[];kruskals=[];lineage=[]
 for factor,column in FACTORS.items():
  levels=ORDERS[factor]
  for metric,metric_col in METRICS.items():
   complete=[r for r in rows if r.get(column) in levels and finite(r.get(metric_col))]
   counts={level:sum(r[column]==level for r in complete) for level in levels};reason=None if all(v>=5 for v in counts.values()) else 'retained_level_below_five_complete_cases'
   lineage.append({'threshold':threshold,'analysis':'RQ1','structural_factor':factor,'emotion_metric':metric,'sample_id_sha256':id_hash(complete),'N':len(complete),'level_counts':counts,'comment_ranges':{level:[min(float(r['Emotion_Comment_Count']) for r in complete if r[column]==level),max(float(r['Emotion_Comment_Count']) for r in complete if r[column]==level)] if counts[level] else None for level in levels}})
   groups=[[float(r[metric_col]) for r in complete if r[column]==level] for level in levels]
   kbase={'threshold':threshold,'structural_factor':factor,'emotion_metric':metric,'N':len(complete),'level_counts':json.dumps(counts,sort_keys=True),'sample_id_sha256':id_hash(complete),'threshold_sample_n':len(rows),'excluded_n':len(rows)-len(complete)}
   kruskals.append({**kbase,**(kruskal_omnibus(groups) if reason is None else unavailable_record({},reason))})
   for variant in VARIANTS:
    base={**kbase,'model':variant,'log_comment_mean':None,'log_comment_sd':None}
    X,mean,sd,design_reason=design(complete,factor,column,variant) if complete else (None,None,None,'empty_complete_sample')
    base.update(log_comment_mean=mean,log_comment_sd=sd)
    if reason or design_reason:
     base=unavailable_record(base,reason or design_reason);models.append(base);means+=level_rows(base,levels);contrasts+=contrast_rows(base,levels);continue
    fit=fit_fractional_logit([float(r[metric_col]) for r in complete],X,['intercept',*levels[1:]])
    omnibus=wald_omnibus(fit,len(levels)-1) if fit['status']=='ok' else fit
    model={**base,**omnibus,'condition_number':fit.get('condition_number'),'condition_review_flag':fit.get('condition_review_flag'),'iterations':fit.get('iterations'),'design_rank':fit.get('design_rank'),'converged':fit.get('converged'),'fit_warnings':json.dumps(fit.get('warnings',[]))}
    models.append(model);means+=level_rows(base|{'reason':model.get('reason')},levels,fit if model['status']=='ok' else None,X);contrasts+=contrast_rows(base|{'reason':model.get('reason')},levels,fit if model['status']=='ok' else None,X)
 return models,means,contrasts,kruskals,lineage

def screen_seed(t,feature,metric): return int.from_bytes(hashlib.sha256(f'20260924|E1v2|{t}|{feature}|{metric}'.encode()).digest()[:8],'big')

def bootstrap(x,y,c,seed,reps):
 if reps<=0: raise ValueError('bootstrap_attempts_must_be_positive')
 rng=np.random.Generator(np.random.PCG64(seed));u=[];a=[];d=[]
 for _ in range(reps):
  ix=rng.integers(0,len(x),len(x));o=spearmanr(x[ix],y[ix]);p=partial_rank_correlation(x[ix],y[ix],c[ix])
  if np.isfinite(o.statistic) and p['status']=='ok': u.append(float(o.statistic));a.append(p['rho']);d.append(p['rho']-float(o.statistic))
 stable=len(u)>=int(np.ceil(.95*reps));q=lambda z:np.quantile(z,[.025,.975],method='linear').tolist() if stable else [None,None]
 return {'bootstrap_attempted_draws':reps,'bootstrap_valid_draws':len(u),'bootstrap_generator':'PCG64','bootstrap_status':'ok' if stable else 'bootstrap_unstable','spearman_ci95':q(u),'partial_ci95':q(a),'difference_ci95':q(d)}

def rq2(rows,threshold,reps):
 associations=[];diagnostics=[];lineage=[]
 for feature,column in CHANGES.items():
  drows=[r for r in rows if finite(r.get(column))];d=spearmanr(np.asarray([float(r[column]) for r in drows]),np.asarray([float(r['Emotion_Comment_Count']) for r in drows]))
  diagnostics.append({'threshold':threshold,'change_feature':feature,'N':len(drows),'status':'ok' if np.isfinite(d.statistic) else 'unavailable','reason':None if np.isfinite(d.statistic) else 'constant_input_rank','rho_spearman':None if not np.isfinite(d.statistic) else float(d.statistic),'p_value':None if not np.isfinite(d.pvalue) else float(d.pvalue),'p_method':'scipy_spearman_two_sided'})
  for metric,metric_col in METRICS.items():
   complete=[r for r in rows if finite(r.get(column)) and finite(r.get(metric_col))];x=np.asarray([float(r[column]) for r in complete]);y=np.asarray([float(r[metric_col]) for r in complete]);c=np.asarray([float(r['Emotion_Comment_Count']) for r in complete]);partial=partial_rank_correlation(x,y,c);ordinary=spearmanr(x,y);seed=screen_seed(threshold,feature,metric)
   status='ok' if np.isfinite(ordinary.statistic) and partial['status']=='ok' else 'unavailable';reason=None if status=='ok' else partial.get('reason','constant_input_rank')
   boot=bootstrap(x,y,c,seed,reps) if status=='ok' else {'bootstrap_attempted_draws':reps,'bootstrap_valid_draws':0,'bootstrap_generator':'PCG64','bootstrap_status':'unavailable','spearman_ci95':[None,None],'partial_ci95':[None,None],'difference_ci95':[None,None]}
   associations.append({'threshold':threshold,'change_feature':feature,'emotion_metric':metric,'N':len(complete),'nonzero_change_n':int(sum(x!=0)),'unique_change_values':len(set(x)),'status':status,'reason':reason,'rho_spearman':None if not np.isfinite(ordinary.statistic) else float(ordinary.statistic),'p_spearman':None if not np.isfinite(ordinary.pvalue) else float(ordinary.pvalue),'rho_partial_comment_count':partial.get('rho'),'p_value':partial.get('p_value'),'p_method':partial.get('p_method'),'unadjusted_ci95_low':boot['spearman_ci95'][0],'unadjusted_ci95_high':boot['spearman_ci95'][1],'partial_ci95_low':boot['partial_ci95'][0],'partial_ci95_high':boot['partial_ci95'][1],'difference_partial_minus_unadjusted_ci95_low':boot['difference_ci95'][0],'difference_partial_minus_unadjusted_ci95_high':boot['difference_ci95'][1],'bootstrap_seed':seed,**boot})
   associations[-1].update(sample_id_sha256=id_hash(complete),threshold_sample_n=len(rows),excluded_n=len(rows)-len(complete),ci_method='paired_issue_percentile_refit_ranks',unadjusted_status='ok' if np.isfinite(ordinary.statistic) else 'unavailable',partial_status=partial['status'])
   lineage.append({'threshold':threshold,'analysis':'RQ2','change_feature':feature,'emotion_metric':metric,'sample_id_sha256':id_hash(complete),'N':len(complete)})
 return associations,diagnostics,lineage

def analyze_rows(rows,thresholds=THRESHOLDS,bootstrap_reps=5000,validate_input=False):
 rows=validate(rows) if validate_input else [group_row(r) for r in rows];out={k:[] for k in ('rq1_models','rq1_level_means','rq1_contrasts','rq1_kruskal','rq2_associations','change_comment_diagnostics','sample_lineage')}
 for threshold in thresholds:
  current=sample(rows,threshold);m,me,c,k,l=rq1(current,threshold);a,d,l2=rq2(current,threshold,bootstrap_reps);out['rq1_models']+=m;out['rq1_level_means']+=me;out['rq1_contrasts']+=c;out['rq1_kruskal']+=k;out['rq2_associations']+=a;out['change_comment_diagnostics']+=d;out['sample_lineage']+=l+l2
  for variant in VARIANTS: apply_family([r for r in m if r['model']==variant],f'rq1_omnibus_t{threshold}_{variant}',8,'fdr_bh');apply_family([r for r in c if r['model']==variant],f'rq1_contrasts_t{threshold}_{variant}',50,'holm')
  apply_family([r for r in k if r['threshold']==threshold],f'rq1_kruskal_t{threshold}',8,'fdr_bh');apply_family([r for r in a if r['threshold']==threshold],f'rq2_partial_t{threshold}',16,'fdr_bh')
  ordinary_family = [{'p_value': r['p_spearman']} for r in a]
  apply_family(ordinary_family,f'rq2_unadjusted_t{threshold}',16,'fdr_bh')
  for r, ordinary in zip(a, ordinary_family):
   for field in ('q_value','family_id','family_size_planned','family_size_valid','correction_method'):
    r['partial_'+field] = r.pop(field)
    r['unadjusted_'+field] = ordinary[field]
   r['p_partial'] = r['p_value']
   r['unadjusted_p_method'] = 'scipy_spearman_two_sided'
  apply_family([r for r in d if r['threshold']==threshold],f'change_comment_t{threshold}',8,'fdr_bh')
 for row in out['rq1_level_means']:
  row.update(family_id='descriptive_means_no_test',family_size_planned=0,family_size_valid=0,p_value=None,p_method='not_tested_descriptive_mean')
 for table in out.values():
  for row in table:
   if row.get('status')=='unavailable':
    row.setdefault('p_value',None)
    row.setdefault('p_method','unavailable')
 return out

def strict(value):
 if isinstance(value,float) and not np.isfinite(value): return None
 if isinstance(value,dict): return {k:strict(v) for k,v in value.items()}
 if isinstance(value,list): return [strict(v) for v in value]
 return value

def validate_output(result, rows, attempts):
    """Check identities, not merely row counts, before accepting any run."""
    from itertools import product, combinations
    expected = {}
    expected['rq1_models'] = set(product(THRESHOLDS, FACTORS, METRICS, VARIANTS))
    expected['rq1_level_means'] = {
        (t,f,m,v,l) for t,f,m,v in expected['rq1_models'] for l in ORDERS[f]
    }
    expected['rq1_contrasts'] = {
        (t,f,m,v,a,b) for t,f,m,v in expected['rq1_models'] for a,b in combinations(ORDERS[f],2)
    }
    expected['rq1_kruskal'] = set(product(THRESHOLDS, FACTORS, METRICS))
    expected['rq2_associations'] = set(product(THRESHOLDS, CHANGES, METRICS))
    expected['change_comment_diagnostics'] = set(product(THRESHOLDS, CHANGES))
    keys = {
        'rq1_models': ('threshold','structural_factor','emotion_metric','model'),
        'rq1_level_means': ('threshold','structural_factor','emotion_metric','model','level'),
        'rq1_contrasts': ('threshold','structural_factor','emotion_metric','model','earlier_level','later_level'),
        'rq1_kruskal': ('threshold','structural_factor','emotion_metric'),
        'rq2_associations': ('threshold','change_feature','emotion_metric'),
        'change_comment_diagnostics': ('threshold','change_feature'),
    }
    for name, planned in expected.items():
        actual = [tuple(row[k] for k in keys[name]) for row in result[name]]
        if len(actual) != len(set(actual)) or set(actual) != planned:
            raise ValueError('screen_key_mismatch:' + name)
    counts = {t: len(sample(rows,t)) for t in THRESHOLDS}
    if counts != {1:784,5:614,10:441}:
        raise ValueError('threshold_sample_count_mismatch')
    expected_n = {'Issue type': (783,614,441), 'Priority':(782,612,439),
                  'Version count':(784,614,441),'Issue links':(784,614,441)}
    for row in result['rq1_models']:
        if row['N'] != expected_n[row['structural_factor']][THRESHOLDS.index(row['threshold'])]:
            raise ValueError('rq1_sample_mismatch')
    issues = []
    for name in expected:
        for row in result[name]:
            if row['status'] != 'ok':
                issues.append({'table':name,'key':[row[k] for k in keys[name]],'reason':row.get('reason')})
    for row in result['rq1_models']:
        if row.get('condition_review_flag') or row.get('fit_warnings') != '[]':
            issues.append({'table':'rq1_models','reason':'fit_diagnostic_requires_review'})
    for row in result['rq2_associations']:
        if row['bootstrap_attempted_draws'] != attempts or row['bootstrap_status'] != 'ok':
            issues.append({'table':'rq2_associations','reason':'bootstrap_requires_review'})
    return {'screen_keys_verified':True,'coverage':{k:len(v) for k,v in expected.items()},
            'threshold_sample_counts':counts,'review_required':issues}
