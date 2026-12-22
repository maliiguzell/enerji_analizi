"""Gün sonu bilgisiyle ertesi takvim gününün Appliances enerjisini tahmin eder."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
TABLE = ROOT/'tables'; FIG = ROOT/'figures'; DATA = ROOT/'data'
for p in (TABLE, FIG, DATA/'processed'): p.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi':140,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})
COLOR='#236b79'
def save(name):
    plt.tight_layout(); plt.savefig(FIG/f'{name}.png', bbox_inches='tight'); plt.close()

def metrics(y, pred, low, high):
    y=np.asarray(y); pred=np.asarray(pred); e=pred-y
    return {'MAE':float(np.mean(abs(e))), 'RMSE':float(np.sqrt(np.mean(e**2))),
            'WAPE':float(100*np.sum(abs(e))/np.sum(abs(y))),
            'bias':float(np.mean(e)), 'high_MAE':float(np.mean(abs(e[y>=high]))),
            'low_MAE':float(np.mean(abs(e[y<=low])))}
raw=pd.read_csv(DATA/'raw'/'energydata_complete.csv',parse_dates=['date'])
temp_cols=[f'T{i}' for i in range(1,10)]+['T_out']
rh_cols=[f'RH_{i}' for i in range(1,10)]+['RH_out']
profile=pd.DataFrame({'dtype':raw.dtypes.astype(str),'missing':raw.isna().sum(),'distinct':raw.nunique(),'min':raw.min(),'max':raw.max()})
profile.to_csv(TABLE/'01_column_profile.csv')
raw['day']=raw.date.dt.normalize()
raw.groupby('day').apply(lambda x:x.isna().sum(),include_groups=False).to_csv(TABLE/'02_missing_by_day.csv')
duplicates=int(raw.date.duplicated().sum())
bad_energy=int(((raw.Appliances<0)|(raw.lights<0)).sum())
bad_rh=int(((raw[rh_cols]<0)|(raw[rh_cols]>100)).sum().sum())
bad_temp=int(((raw[temp_cols]<-30)|(raw[temp_cols]>50)).sum().sum())
assert duplicates==0 and raw.isna().sum().sum()==0 and bad_energy==bad_rh==bad_temp==0
assert ((raw.date.dt.minute % 10 == 0)&(raw.date.dt.second == 0)).all()
raw=raw.sort_values('date')
g=raw.groupby('day')
coverage=g.date.agg(samples='size',unique='nunique').asfreq('D').fillna(0)
coverage['expected']=144
coverage['coverage_pct']=coverage.unique/144*100
coverage['complete']=(coverage.samples==144)&(coverage.unique==144)
coverage.to_csv(TABLE/'03_coverage.csv')
# Reindex the calendar first. Missing days stay NaN and cannot be misread as a lag.
daily=g.agg(daily_energy_kwh=('Appliances',lambda x:x.sum()/1000),
    lights_kwh=('lights',lambda x:x.sum()/1000), outdoor_mean=('T_out','mean'),
    outdoor_min=('T_out','min'),outdoor_max=('T_out','max'),
    humidity_mean=('RH_out','mean'), humidity_std=('RH_out','std'),
    indoor_mean=('T4','mean'), wind_mean=('Windspeed','mean')).reindex(coverage.index)
daily['outdoor_range']=daily.outdoor_max-daily.outdoor_min
daily['office_outdoor_gap']=daily.indoor_mean-daily.outdoor_mean
# Weather-related heating proxy: not measured HVAC use.
daily['heating_gap']=np.maximum(0,18-daily.outdoor_mean)
daily.loc[~coverage.complete,:]=np.nan
daily['complete']=coverage.complete
daily.to_csv(DATA/'processed'/'daily.csv')
valid=daily[daily.complete].copy()
assert len(valid)>=90
y=valid.daily_energy_kwh
q1,q3=y.quantile([.25,.75]); iqr=q3-q1
outliers=y[(y<q1-1.5*iqr)|(y>q3+1.5*iqr)]
valid.assign(day_of_week=valid.index.day_name(),weekend=valid.index.day_of_week>=5).to_csv(TABLE/'04_daily_eda.csv')
# EDA visualizations
plt.figure(figsize=(10,3.6)); plt.plot(y.index,y,color=COLOR,linewidth=1);plt.ylabel('kWh');plt.title('Tam günlerin enerji tüketimi');save('01_daily_series')
plt.figure(figsize=(6,3.5));plt.hist(y,bins=16,color=COLOR,edgecolor='white');plt.axvline(y.median(),color='#c65a36',label='Medyan');plt.xlabel('kWh/gün');plt.legend();save('02_distribution')
plt.figure(figsize=(6,3.5));plt.scatter(valid.outdoor_mean,y,alpha=.7,color=COLOR);plt.xlabel('Dış sıcaklık ortalaması (°C)');plt.ylabel('Enerji (kWh)');save('03_weather')
plt.figure(figsize=(8,3.5));plt.boxplot([y[y.index.day_of_week==i] for i in range(7)],tick_labels=['Pzt','Sal','Çar','Per','Cum','Cmt','Paz']);plt.ylabel('kWh');save('04_weekdays')
plt.figure(figsize=(10,3.3));plt.plot(coverage.index,coverage.coverage_pct,color=COLOR);plt.axhline(100,ls='--',color='#555555');plt.ylim(0,105);plt.ylabel('Kapsama (%)');save('05_coverage')
plt.figure(figsize=(6,3.5));plt.scatter(valid.lights_kwh,y,color=COLOR,alpha=.65);plt.xlabel('Aydınlatma (kWh)');plt.ylabel('Appliances (kWh)');save('06_lights')
# Feature matrix (target date t, every measured feature ends at t-1).
f=pd.DataFrame(index=daily.index)
f['daily_energy_kwh']=daily.daily_energy_kwh
f['weekday_sin']=np.sin(2*np.pi*f.index.day_of_week/7)
f['weekday_cos']=np.cos(2*np.pi*f.index.day_of_week/7)
f['weekend']=(f.index.day_of_week>=5).astype(int)
f['month']=f.index.month
for k in [1,7]: f[f'lag_{k}']=daily.daily_energy_kwh.shift(k)
past=daily.daily_energy_kwh.shift(1)
for k in [3,7]: f[f'mean_{k}']=past.rolling(k,min_periods=k).mean()
f['std_7']=past.rolling(7,min_periods=7).std()
f['max_7']=past.rolling(7,min_periods=7).max()
weather=['outdoor_mean','outdoor_min','outdoor_max','outdoor_range','humidity_mean','humidity_std','office_outdoor_gap','lights_kwh','heating_gap','wind_mean']
for x in weather: f[f'{x}_prev']=daily[x].shift(1)
f=f.dropna()
assert (f.lag_1==daily.daily_energy_kwh.shift(1).loc[f.index]).all()
assert np.allclose(f.mean_7,daily.daily_energy_kwh.shift(1).rolling(7).mean().loc[f.index])
for x in weather: assert np.allclose(f[f'{x}_prev'],daily[x].shift(1).loc[f.index])
f.to_csv(DATA/'processed'/'model_matrix.csv')
# Explicit chronological partitions; validation chooses architecture and settings.
n=len(f); a=int(.69*n); b=a+int(.16*n)
train,val,test=f.iloc[:a],f.iloc[a:b],f.iloc[b:]
assert train.index.max()<val.index.min()<val.index.max()<test.index.min()
low,high=train.daily_energy_kwh.quantile([.25,.75])
features=[c for c in f if c!='daily_energy_kwh']
core=[c for c in features if not c.endswith('_prev')]
sets={'history_calendar':core,'full':features}
rows=[]; candidates={}
def build(kind,params):
    if kind=='ElasticNet': return Pipeline([('scale',StandardScaler()),('model',ElasticNet(max_iter=20000,**params))])
    return Pipeline([('model',HistGradientBoostingRegressor(random_state=42,max_iter=100,**params))])
for lag in ['lag_1','lag_7']:
    pred=val[lag]; m=metrics(val.daily_energy_kwh,pred,low,high)
    rows.append({'id':lag,'model':'Naive','features':lag,'params':'{}','seconds':0,**m})
for name,cols in sets.items():
    for kind,grid in [('ElasticNet',[{'alpha':.1,'l1_ratio':.3},{'alpha':.5,'l1_ratio':.5},{'alpha':1.,'l1_ratio':.5}]),
                       ('HistGradientBoosting',[{'max_leaf_nodes':5,'min_samples_leaf':12,'learning_rate':.05},{'max_leaf_nodes':9,'min_samples_leaf':16,'learning_rate':.05}])]:
        for i,params in enumerate(grid):
            ident=f'{kind}_{name}_{i+1}'; estimator=build(kind,params)
            tic=perf_counter(); estimator.fit(train[cols],train.daily_energy_kwh); elapsed=perf_counter()-tic
            pred=estimator.predict(val[cols]); m=metrics(val.daily_energy_kwh,pred,low,high)
            rows.append({'id':ident,'model':kind,'features':name,'params':json.dumps(params),'seconds':elapsed,**m})
            candidates[ident]=(kind,cols,params)
exp=pd.DataFrame(rows)
# Relative operational loss: equal-weighted MAE, RMSE, and high-day MAE.
# Denominators fixed to the better validation baseline according to the same score.
ref=exp.iloc[0]
for field in ['MAE','RMSE','high_MAE']: exp[field+'_relative']=exp[field]/ref[field]
exp['selection_score']=exp[['MAE_relative','RMSE_relative','high_MAE_relative']].mean(axis=1)
exp=exp.sort_values(['selection_score','MAE'])
exp.to_csv(TABLE/'05_validation_experiments.csv',index=False)
base=exp[exp.model=='Naive'].iloc[0].id
winner=exp[exp.model!='Naive'].iloc[0]
chosen=winner.id
# Final test only here after every decision fixed. No test-driven re-selection.
kind,cols,params=candidates[chosen]
fit=build(kind,params); fit.fit(pd.concat([train,val])[cols],pd.concat([train,val]).daily_energy_kwh)
actual=test.daily_energy_kwh; predicted=fit.predict(test[cols]); naive=test[base].to_numpy()
preds=pd.DataFrame({'actual':actual,'ml_prediction':predicted,'baseline_prediction':naive},index=test.index)
preds['error']=preds.ml_prediction-preds.actual; preds['abs_error']=preds.error.abs()
preds['segment']=np.select([actual>=high,actual<=low],['high','low'],default='middle')
preds.to_csv(TABLE/'06_test_predictions.csv')
final=pd.DataFrame([{'model':base,**metrics(actual,naive,low,high)},{'model':chosen,**metrics(actual,predicted,low,high)}])
for key in ['MAE','RMSE','WAPE']: final[key+'_improvement_pct']=(1-final[key]/final.iloc[0][key])*100
final.to_csv(TABLE/'07_final_metrics.csv',index=False)
preds.nlargest(5,'abs_error').to_csv(TABLE/'08_top5_errors.csv')
segment=preds.groupby('segment').apply(lambda s:pd.Series({'n':len(s),'ML_MAE':s.abs_error.mean(),'ML_bias':s.error.mean(),'baseline_MAE':abs(s.baseline_prediction-s.actual).mean()}),include_groups=False)
segment.to_csv(TABLE/'09_segments.csv')
case_indices={'highest_actual':actual.idxmax(),'lowest_actual':actual.idxmin(),'max_positive_error':preds.error.idxmax(),'max_negative_error':preds.error.idxmin()}
# Extreme roles may coincide. Include additional distinct days by descending absolute error.
for day in preds.abs_error.sort_values(ascending=False).index:
    if len(set(case_indices.values()))>=4: break
    if day not in case_indices.values(): case_indices[f'additional_error_{len(case_indices)-3}']=day
cases=pd.DataFrame([{'case':case,'date':day,**preds.loc[day].to_dict(),**test.loc[day,cols].to_dict()} for case,day in case_indices.items()])
cases.to_csv(TABLE/'10_cases.csv',index=False)
# Importance on validation using train-only estimator: final test not used for interpretation tuning.
pre=build(kind,params); pre.fit(train[cols],train.daily_energy_kwh)
pi=permutation_importance(pre,val[cols],val.daily_energy_kwh,scoring='neg_mean_absolute_error',n_repeats=40,random_state=42)
importance=pd.DataFrame({'feature':cols,'MAE_increase':pi.importances_mean,'std':pi.importances_std}).sort_values('MAE_increase',ascending=False)
importance.to_csv(TABLE/'11_importance.csv',index=False)
plt.figure(figsize=(8,3.8));plt.plot(actual.index,actual,'o-',label='Gerçek',color='#343b45');plt.plot(actual.index,predicted,'o-',label='ML',color=COLOR);plt.plot(actual.index,naive,'--',label='Baseline',color='#c65a36');plt.ylabel('kWh');plt.xticks(rotation=30);plt.legend();save('07_actual_prediction')
plt.figure(figsize=(8,3.5));plt.bar(preds.index,preds.error,color=np.where(preds.error<0,'#c65a36',COLOR));plt.axhline(0,color='black',lw=.7);plt.ylabel('Tahmin - gerçek (kWh)');plt.xticks(rotation=30);save('08_error_time')
plt.figure(figsize=(6,3.5));plt.hist(preds.error,bins=10,color=COLOR,edgecolor='white');plt.axvline(0,color='#c65a36');plt.xlabel('Hata (kWh)');save('09_error_distribution')
plt.figure(figsize=(6,4));span=[min(actual.min(),predicted.min()),max(actual.max(),predicted.max())];plt.scatter(actual,predicted,color=COLOR);plt.plot(span,span,'--',color='#444');plt.xlabel('Gerçek (kWh)');plt.ylabel('Tahmin (kWh)');save('10_actual_scatter')
plt.figure(figsize=(7,5.2));p=importance.sort_values('MAE_increase');plt.barh(p.feature,p.MAE_increase,color=COLOR);plt.axvline(0,color='black');plt.xlabel('Permütasyonda MAE artışı (kWh)');save('11_importance')
summary={'raw_shape':[len(raw),len(raw.columns)-1],'raw_start':str(raw.date.min()),'raw_end':str(raw.date.max()),'duplicate':duplicates,'missing':int(raw.isna().sum().sum()),'bad_energy':bad_energy,'bad_rh':bad_rh,'bad_temp':bad_temp,'valid_days':len(valid),'all_days':len(daily),'excluded':coverage[~coverage.complete].reset_index().to_dict('records'),'daily_stats':y.describe().to_dict(),'outliers':{str(k.date()):v for k,v in outliers.items()},'weekdays_mean':float(y[y.index.day_of_week<5].mean()),'weekends_mean':float(y[y.index.day_of_week>=5].mean()),'weekday_means':y.groupby(y.index.day_of_week).mean().to_dict(),'monthly_means':y.groupby(y.index.month).mean().to_dict(),'corr_weather':float(y.corr(valid.outdoor_mean)),'corr_lights':float(y.corr(valid.lights_kwh)),'corr_lag1':float(f.daily_energy_kwh.corr(f.lag_1)),'corr_lag7':float(f.daily_energy_kwh.corr(f.lag_7)),'splits':{k:{'n':len(z),'start':str(z.index.min().date()),'end':str(z.index.max().date())} for k,z in [('train',train),('validation',val),('test',test)]},'thresholds':{'low':float(low),'high':float(high)},'base':base,'selected_ml':chosen,'validation_winner':exp.iloc[0].id,'features':features,'versions':{'pandas':pd.__version__,'numpy':np.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__}}
(TABLE/'summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
print(json.dumps(summary,indent=2,default=str)); print(exp[['id','MAE','RMSE','high_MAE','selection_score']].to_string(index=False));print(final.to_string(index=False));print(segment.to_string());print(cases[['case','date','actual','ml_prediction','error']].to_string(index=False));print(importance.head(6).to_string(index=False))
