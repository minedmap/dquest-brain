import sys,time; sys.path.insert(0,'.')
from model import run_exp, default_params as P
import utils as utl
n=int(sys.argv[1]); P=dict(P); P['n_run']=n
sugar=[720575940624963786,720575940630233916,720575940637568838,720575940638202345,720575940617000768,720575940630797113,720575940632889389,720575940621754367,720575940621502051,720575940640649691,720575940639332736,720575940616885538,720575940639198653,720575940620900446,720575940617937543,720575940632425919,720575940633143833,720575940612670570,720575940628853239,720575940629176663,720575940611875570]
cfg=dict(path_res='../results',path_comp='./2023_03_23_completeness_630_final.csv',path_con='./2023_03_23_connectivity_630_final.parquet',n_proc=int(sys.argv[2]))
t=time.time(); run_exp(exp_name=f'sugar_n{n}',neu_exc=sugar,params=P,**cfg); print('sec',time.time()-t)
df=utl.load_exps([f'../results/sugar_n{n}.parquet'])
r,_=utl.get_rate(df,t_run=P['t_run'],n_run=n)
r=r.sort_values(r.columns[0],ascending=False); print('active',len(r)); print(r.head(30))
print('MN9 720575940660219265 rate:', r.loc[720575940660219265].values if 720575940660219265 in r.index else 'silent')
