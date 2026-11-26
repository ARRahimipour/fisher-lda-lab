"""Reproducible nested cross-validation and robustness experiments."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import argparse,json,time,platform
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from sklearn.datasets import load_iris,load_wine,load_breast_cancer,make_moons
from sklearn.model_selection import RepeatedStratifiedKFold,StratifiedKFold,GridSearchCV,train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,log_loss,roc_auc_score,ConfusionMatrixDisplay
from src.fisher import FisherLDA
ROOT=Path(__file__).resolve().parent
SEED=42

def datasets():
    for name,loader in [('Iris',load_iris),('Wine',load_wine),('Breast Cancer',load_breast_cancer)]:
        d=loader(); yield name,d.data,d.target,list(d.feature_names),list(d.target_names)
    X,y=make_moons(n_samples=300,noise=.22,random_state=SEED); yield 'Two Moons',X,y,['x1','x2'],['0','1']

def models(c,d):
    m=min(c-1,d); p=lambda *x:make_pipeline(StandardScaler(),*x)
    return {'Fisher LDA':(p(FisherLDA()),{}),'Reference LDA':(p(LinearDiscriminantAnalysis(solver='eigen')),{}),
    'Adaptive Fisher':(p(FisherLDA()),{'fisherlda__alpha':[.001,.01,.1,.5],'fisherlda__n_components':list(range(1,m+1))}),
    'Kernel Fisher':(p(Nystroem(kernel='rbf',random_state=SEED,n_components=32),FisherLDA()),{'nystroem__gamma':[.1,1.],'fisherlda__alpha':[.01,.1]}),
    'PCA + LDA':(p(PCA(n_components=m),FisherLDA()),{}),'QDA':(p(QuadraticDiscriminantAnalysis()),{'quadraticdiscriminantanalysis__reg_param':[.01,.1,.5]}),
    'Logistic':(p(LogisticRegression(max_iter=3000)),{'logisticregression__C':[.1,1,10]}),
    'RBF SVM':(p(SVC(probability=True,random_state=SEED)),{'svc__C':[.1,1,10],'svc__gamma':['scale',.1]}),'Majority':(DummyClassifier(strategy='prior'),{})}

def fit_search(est,grid,X,y,seed):
    if not grid:return est.fit(X,y),{},0
    s=GridSearchCV(est,grid,cv=StratifiedKFold(3,shuffle=True,random_state=seed),scoring='balanced_accuracy',error_score='raise');s.fit(X,y)
    return s.best_estimator_,s.best_params_,3*len(s.cv_results_['params'])

def metrics(y,pred,p,classes):
    target=(y[:,None]==classes).astype(float); conf=p.max(axis=1); correct=classes[p.argmax(axis=1)]==y; bins=np.minimum((conf*10).astype(int),9)
    ece=sum(mask.mean()*abs(correct[mask].mean()-conf[mask].mean()) for i in range(10) if (mask:=bins==i).any())
    auc=roc_auc_score(y,p[:,1]) if len(classes)==2 else roc_auc_score(y,p,multi_class='ovr',average='macro',labels=classes)
    return dict(accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro',zero_division=0),log_loss=log_loss(y,p,labels=classes),brier=np.mean(np.sum((target-p)**2,axis=1)),ece=ece,auc=auc)

def savefig(fig,name,out):
    fig.tight_layout();fig.savefig(out/name,dpi=160,bbox_inches='tight');plt.close(fig)

def paired(df):
    rows=[]
    for dataset,sub in df.groupby('dataset'):
        p=sub.pivot(index=['repeat','fold'],columns='model',values='balanced_accuracy'); sizes=sub.drop_duplicates(['repeat','fold']); ratio=(sizes.test_n/sizes.train_n).mean(); local=[]
        for name in ['Adaptive Fisher','Kernel Fisher','PCA + LDA','RBF SVM']:
            dif=(p[name]-p['Fisher LDA']).to_numpy(); n=len(dif); avg=dif.mean(); se=np.sqrt((1/n+ratio)*dif.var(ddof=1)); crit=t.ppf(.975,n-1); pv=2*t.sf(abs(avg/se),n-1) if se>0 else (1. if avg==0 else np.nan)
            local.append(dict(dataset=dataset,comparison=name+' - Fisher LDA',difference=avg,ci_low=avg-crit*se,ci_high=avg+crit*se,p=pv))
        order=sorted([i for i,r in enumerate(local) if np.isfinite(r['p'])],key=lambda i:local[i]['p']); running=0
        for j,i in enumerate(order):
            running=max(running,min(1,(len(order)-j)*local[i]['p']));local[i]['holm_p']=running
        rows.extend(local)
    return pd.DataFrame(rows)

def run(out,repeats):
    out.mkdir(exist_ok=True,parents=True);results=[];predictions=[];tuning=[];meta=[];diag=[];stress=[];null=[];splits=[]
    for name,X,y,features,labels in datasets():
        classes=np.unique(y);c=len(classes);d=X.shape[1];slug=name.lower().replace(' ','_');frame=pd.DataFrame(X,columns=features);frame['target']=y;frame.to_csv(ROOT/'data'/(slug+'.csv'),index_label='sample_id');meta.append(dict(dataset=name,samples=len(y),features=d,classes=c,class_counts=np.bincount(y).tolist(),class_names=labels))
        outer=RepeatedStratifiedKFold(n_splits=5,n_repeats=repeats,random_state=SEED)
        for i,(tr,te) in enumerate(outer.split(X,y)):
            fitted={};key=dict(dataset=name,repeat=i//5+1,fold=i%5+1);splits.append(dict(**key,train_ids=tr.tolist(),test_ids=te.tolist(),inner_seed=SEED+i))
            for model,(est,grid) in models(c,d).items():
                start=time.perf_counter();fitted[model],params,nfits=fit_search(est,grid,X[tr],y[tr],SEED+i);elapsed=time.perf_counter()-start;m=fitted[model];p=m.predict_proba(X[te]);pred=m.predict(X[te]);k=dict(**key,model=model)
                results.append(dict(**k,train_n=len(tr),test_n=len(te),fit_seconds=elapsed,inner_fits=nfits,**metrics(y[te],pred,p,classes)));tuning.append(dict(**k,parameters=json.dumps(params)))
                for j,idx in enumerate(te):predictions.append(dict(**k,sample_id=int(idx),actual=int(y[idx]),predicted=int(pred[j]),probabilities=json.dumps(p[j].tolist())))
            a=fitted['Fisher LDA'].named_steps['fisherlda']; actual=fitted['Fisher LDA'].predict_proba(X[te]);other=fitted['Reference LDA'].predict_proba(X[te]);np.testing.assert_allclose(actual,other,atol=1e-7)
            residual=np.linalg.norm(a.Sb_@a.W_-(a.Sw_effective_@a.W_)*a.eigenvalues_)/max(np.linalg.norm(a.Sb_@a.W_),1e-15);diag.append(dict(**key,relative_eigen_residual=residual,condition=np.linalg.cond(a.Sw_),probability_max_error=np.max(np.abs(actual-other))))
        print('Nested CV complete:',name,flush=True)
        tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED);chosen=['Fisher LDA','Adaptive Fisher','Kernel Fisher','RBF SVM'];fitted={k:fit_search(*models(c,d)[k],X[tr],y[tr],SEED)[0] for k in chosen};rng=np.random.default_rng(SEED);scale=X[tr].std(axis=0)
        for rep in range(20):
            eps=rng.normal(size=X[te].shape)*scale
            for level in [0,.1,.25,.5,1.]:
                for model,m in fitted.items():stress.append(dict(dataset=name,trial=rep,model=model,sigma=level,balanced_accuracy=balanced_accuracy_score(y[te],m.predict(X[te]+level*eps))))
        if name=='Iris':
            for rep in range(100):
                m=make_pipeline(StandardScaler(),FisherLDA()).fit(X[tr],rng.permutation(y[tr]));null.append(dict(trial=rep,balanced_accuracy=balanced_accuracy_score(y[te],m.predict(X[te]))))
            pd.DataFrame(null).to_csv(out/'iris_label_shuffle.csv',index=False);m=fitted['Fisher LDA'];a=m.named_steps['fisherlda'];z=a.transform(m.named_steps['standardscaler'].transform(X));fig,ax=plt.subplots(figsize=(7,4.2))
            for k in classes:
                idx=tr[y[tr]==k];pts=ax.scatter(z[idx,0],z[idx,1],label=labels[k],alpha=.65);idx=te[y[te]==k];ax.scatter(z[idx,0],z[idx,1],marker='x',color=pts.get_facecolor()[0])
            ax.set(xlabel='LD1',ylabel='LD2',title='Iris: training-fitted projection (test = crosses)');ax.legend();savefig(fig,'iris_projection.png',out)
            fig,ax=plt.subplots(figsize=(5,4));ConfusionMatrixDisplay.from_predictions(y[te],m.predict(X[te]),display_labels=labels,ax=ax,colorbar=False);savefig(fig,'iris_confusion.png',out)
            (out/'iris_matrices.json').write_text(json.dumps(dict(Sw=a.Sw_.tolist(),Sb=a.Sb_.tolist(),W=a.W_.tolist(),eigenvalues=a.eigenvalues_.tolist(),ratio=a.explained_ratio_.tolist()),indent=2))
    df=pd.DataFrame(results);df.to_csv(out/'outer_folds.csv',index=False);pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False);pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False);pd.DataFrame(diag).to_csv(out/'numerical_checks.csv',index=False);(out/'splits.json').write_text(json.dumps(splits))
    summary=df.groupby(['dataset','model']).agg(balanced_accuracy=('balanced_accuracy','mean'),fold_sd=('balanced_accuracy','std'),accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean'),log_loss=('log_loss','mean'),brier=('brier','mean'),ece=('ece','mean'),auc=('auc','mean'),fit_seconds=('fit_seconds','median')).reset_index();summary.to_csv(out/'summary.csv',index=False);paired(df).to_csv(out/'paired_tests.csv',index=False)
    s=pd.DataFrame(stress);s.to_csv(out/'noise_trials.csv',index=False);ss=s.groupby(['dataset','model','sigma']).balanced_accuracy.agg(['mean','std']).reset_index();ss.to_csv(out/'noise_summary.csv',index=False)
    ranks=summary.copy();ranks['rank']=ranks.groupby('dataset').balanced_accuracy.rank(ascending=False);ranks.groupby('model')['rank'].mean().sort_values().to_csv(out/'mean_ranks.csv')
    pivot=summary.pivot(index='model',columns='dataset',values='balanced_accuracy');fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(pivot*100,vmin=30,vmax=100,aspect='auto',cmap='viridis');ax.set_xticks(range(len(pivot.columns)),pivot.columns);ax.set_yticks(range(len(pivot)),pivot.index)
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):ax.text(j,i,f'{pivot.iloc[i,j]*100:.1f}',ha='center',va='center',color='black' if pivot.iloc[i,j]>.75 else 'white')
    fig.colorbar(im,ax=ax,label='Balanced accuracy (%)');ax.set_title('Nested CV: outer test scores');savefig(fig,'benchmark.png',out)
    fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for ax,(name,g) in zip(axs.flat,ss.groupby('dataset')):
        for model,h in g.groupby('model'):ax.plot(h.sigma,h['mean'],marker='o',label=model)
        ax.set(title=name,xlabel='Noise SD / training feature SD',ylabel='Balanced accuracy',ylim=(.25,1.03))
    axs[0,0].legend(fontsize=7);savefig(fig,'noise.png',out)
    fig,ax=plt.subplots(figsize=(6,3.5));ax.hist(pd.DataFrame(null).balanced_accuracy,bins=np.linspace(0,1,21));ax.axvline(1/3,linestyle='--',label='Chance');ax.set(xlabel='Balanced accuracy',ylabel='Count',title='Iris: shuffled training labels (100 trials)');ax.legend();savefig(fig,'label_shuffle.png',out)
    info=dict(author='Alireza Rahimipour Anaraki',seed=SEED,outer_repeats=repeats,outer_folds=5,inner_folds=3,datasets=meta,outer_evaluations=len(df),inner_candidate_fits=int(df.inner_fits.sum()),environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__));(out/'manifest.json').write_text(json.dumps(info,indent=2));print(summary.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repeats',type=int,default=2);p.add_argument('--output',type=Path,default=ROOT/'results');args=p.parse_args();run(args.output,args.repeats)
