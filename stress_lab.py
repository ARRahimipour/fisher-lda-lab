"""Independent ablation: nuisance dimensions, singularity, and decision boundaries."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from run import *
from sklearn.metrics import balanced_accuracy_score

def main():
    out=ROOT/'results'; X,y=load_iris(return_X_y=True); tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED);rng=np.random.default_rng(SEED+19); rows=[]
    for trial in range(20):
        noise=rng.normal(size=(len(y),160))
        for extra in [0,20,60,120,160]:
            Z=np.column_stack([X,noise[:,:extra]]);scale=StandardScaler().fit(Z[tr]);a,b=scale.transform(Z[tr]),scale.transform(Z[te]); centered=np.vstack([a[y[tr]==k]-a[y[tr]==k].mean(axis=0) for k in np.unique(y)]);rank=np.linalg.matrix_rank(centered);d=a.shape[1]
            for alpha in [0,.001,.01,.1,.5]:
                # Explicit rank guard: a classical solution does not exist in this formulation.
                if alpha==0 and rank<d:
                    rows.append(dict(trial=trial,extra_features=extra,alpha=alpha,rank=rank,dimension=d,status='rank deficient',balanced_accuracy=np.nan));continue
                m=FisherLDA(alpha=alpha).fit(a,y[tr]);rows.append(dict(trial=trial,extra_features=extra,alpha=alpha,rank=rank,dimension=d,status='ok',balanced_accuracy=balanced_accuracy_score(y[te],m.predict(b))))
    df=pd.DataFrame(rows);df.to_csv(out/'nuisance_trials.csv',index=False);s=df.groupby(['alpha','extra_features']).balanced_accuracy.agg(['mean','std','count']).reset_index();s.to_csv(out/'nuisance_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4.4))
    for alpha,g in s.groupby('alpha'):ax.plot(g.extra_features,g['mean'],marker='o',label=f'alpha={alpha:g}')
    ax.axvline(113,color='gray',linestyle='--',label='rank ceiling: d=117');ax.set(xlabel='Added irrelevant Gaussian features',ylabel='Balanced accuracy',title='Iris: singularity and shrinkage',ylim=(.3,1.03));ax.legend(fontsize=8);savefig(fig,'nuisance.png',out)
    X,y=make_moons(n_samples=300,noise=.22,random_state=SEED);tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED);gx,gy=np.meshgrid(np.linspace(X[:,0].min()-.3,X[:,0].max()+.3,220),np.linspace(X[:,1].min()-.3,X[:,1].max()+.3,220));grid=np.c_[gx.ravel(),gy.ravel()];fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,name in zip(axs,['Fisher LDA','Kernel Fisher']):
        model,params,_=fit_search(*models(2,2)[name],X[tr],y[tr],SEED);p=model.predict_proba(grid)[:,1].reshape(gx.shape);ax.contourf(gx,gy,p,levels=np.linspace(0,1,11),cmap='coolwarm',alpha=.6);ax.contour(gx,gy,p,levels=[.5],colors='black');ax.scatter(*X[tr].T,c=y[tr],cmap='coolwarm',s=13,edgecolor='gray',linewidth=.3);ax.scatter(*X[te].T,c=y[te],cmap='coolwarm',marker='x',s=20);ax.set_title(name+f' | BA {balanced_accuracy_score(y[te],model.predict(X[te])):.1%}');ax.set(xlabel='x1',ylabel='x2')
    savefig(fig,'decision_boundaries.png',out)
if __name__=='__main__':main()
