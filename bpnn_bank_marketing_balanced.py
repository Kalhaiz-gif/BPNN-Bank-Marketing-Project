"""ISP560 | Bank Marketing BPNN from scratch using NumPy.
Run: python bpnn_bank_marketing_balanced.py
Quick functional check: python bpnn_bank_marketing_balanced.py --smoke-test
Generate plan only: python bpnn_bank_marketing_balanced.py --plan-only
Reuse a completed search: python bpnn_bank_marketing_balanced.py --reuse-search BPNN_generalization_output/Result_tables
"""

# ==================== 1. IMPORTS AND BASELINE SETTINGS ====================
import os
# Limit BLAS threads for efficient small-matrix calculations.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Save graphs instead of opening windows.
import matplotlib.pyplot as plt

SEED = 42
DATA_FILE = Path(__file__).resolve().parent / 'bank_marketing.xlsx'
SHEET = 'Bank_marketing_sheet'
TEST_SIZE = 0.20  # Holdout excluded from tuning; previously evaluated in old version.
VAL_SIZE = 0.20   # Fixed validation fraction of the development data.
THRESHOLD = 0.5   # Fixed in training search; tuned separately later.
# Fine threshold sweep (0.001 to 0.999). This does NOT retrain the network.
THRESHOLD_VALUES = [i/1000 for i in range(1,1000)]
CHECK_SEEDS = [42,123,2026]
N_RUNS = 55
MAX_ERROR = 0.01  # Final training target: balanced binary cross-entropy.
MOMENTUM = 0.9
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8  # Adam constants.

# Starting configuration, NOT the experimentally selected best model.
BASELINE = dict(train_fraction=0.80, hidden_neurons=20, hidden_layers=1,
                learning_rate=0.01, batch_size=128, activation='sigmoid',
                optimizer='sgd', epochs=100, oversampling_ratio=1.0, l2_lambda=0.0)
NUMERIC = ['age', 'balance', 'day', 'campaign', 'pdays', 'previous']
BINARY = ['default', 'housing', 'loan']
CATEGORICAL = ['job', 'marital', 'education', 'contact', 'month', 'poutcome']

# ==================== 2. EXPERIMENTAL PLAN: 55 RUNS ====================
# OFAT: change only one named hyperparameter per stage; freeze all others.
# Each stage includes its incoming configuration as a reproducibility control.
# Select the winner only after all candidates have been evaluated.
# Fixed epochs during tuning; no early stopping to confound epoch comparison.
# This sequence is a practical search, not a guarantee of a global optimum.
STAGES = [
    # A (01-03): Nested training subsets; identical validation records.
    ('A','train_fraction',[.60,.70,.80],'Investigate training-data allocation'),
    # B (04-08): Target minority/majority ratio; 0 means no oversampling.
    ('B','oversampling_ratio',[0,.25,.5,.75,1.0],'Investigate class balance'),
    # C (09-17): Width only, with one hidden layer.
    ('C','hidden_neurons',[1,5,10,15,20,30,40,50,60],'Find suitable hidden-layer width'),
    # D (18-21): Depth only; every layer has the selected width.
    ('D','hidden_layers',[1,2,3,4],'Investigate network depth'),
    # E (22-24): Hidden activation; output always sigmoid.
    ('E','activation',['sigmoid','tanh','relu'],'Compare hidden activation functions'),
    # F (25-27): Optimizer comparison at a common baseline LR of 0.01.
    # This is conditional, not a comparison of individually optimized optimizers.
    ('F','optimizer',['sgd','momentum','adam'],'Compare weight-update methods'),
    # G (28-33): Batch size before final learning rate tuning.
    ('G','batch_size',[16,32,64,128,256,512],'Investigate mini-batch size'),
    # H (34-41): Learning rate for the chosen optimizer and batch size.
    ('H','learning_rate',[.0001,.0005,.001,.005,.01,.05,.1,.5],'Tune weight-update step size'),
    # I (42-47): L2 penalty; zero is the unregularized control.
    ('I','l2_lambda',[0,.00001,.0001,.001,.01,.1],'Investigate regularization'),
    # J (48-55): Epochs last; assess train/validation loss divergence.
    ('J','epochs',[10,25,50,75,100,150,200,400],'Find training duration and inspect overfitting'),
]


def write_plan(folder):
    """Write the entire experimental plan BEFORE any experiment starts."""
    fixed = BASELINE.copy()
    rows = []
    for stage, factor, values, objective in STAGES:
        for value in values:
            cfg = {**fixed, factor: value}
            rows.append(dict(Experiment=len(rows)+1, Stage=stage, Objective=objective,
                Manipulated_variable=factor, Manipulated_value=value,
                Controlled_variables=json.dumps({k:v for k,v in cfg.items() if k != factor}),
                **cfg, Seed=SEED, Test_fraction=TEST_SIZE, Fixed_validation_fraction=VAL_SIZE,
                Threshold=THRESHOLD, Output_activation='sigmoid', Loss_function='BCE + L2 weight penalty during optimization',
                Output_metrics='Train/validation loss, accuracy, precision, recall, F1, confusion counts'))
        # The actual winning value is unknown until this stage is executed.
        fixed[factor] = f'Best {stage}'
    assert len(rows) == N_RUNS
    pd.DataFrame(rows).to_csv(folder / 'experimental_plan.csv', index=False)


# ==================== 3. LOAD DATA AND PARTITION ====================
def load_data(path):
    df = pd.read_excel(path, sheet_name=SHEET) if path.suffix.lower() == '.xlsx' else pd.read_csv(path, sep=';')
    df.columns = df.columns.str.strip()
    required = set(NUMERIC + BINARY + CATEGORICAL + ['duration', 'y'])
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    y = df['y'].astype(str).str.strip().str.lower().map({'no':0, 'yes':1})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError('Target y must contain both yes and no without missing labels.')
    return df, y.to_numpy(dtype=float).reshape(-1, 1)


def stratified_split(y, holdout, seed=SEED):
    """Preserve yes/no class proportions in both partitions."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for label in [0, 1]:
        ids = rng.permutation(np.flatnonzero(y.ravel() == label))
        n = round(len(ids)*holdout)
        a.extend(ids[n:]); b.extend(ids[:n])
    return rng.permutation(a), rng.permutation(b)


def nested_subset(pool, y, fraction):
    """Select 60%, 70% or 80% of DEVELOPMENT data for fitting.

    Validation remains the same 20% of development. Smaller trials leave
    unused records; they do not change the final 80:20 train/test split.
    Nested subsets make the comparison less sensitive to random sample choice.
    """
    rng = np.random.default_rng(SEED)
    selected = []
    for label in [0, 1]:
        ids = rng.permutation(pool[y[pool].ravel() == label])
        n = round(len(ids)*fraction/(1-VAL_SIZE))
        selected.extend(ids[:n])
    return rng.permutation(selected)


def save_plot(path):
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close('all')


def audit(df, y, tables, plots):
    """Inspect development data, not the unseen test set."""
    df.info()
    pd.DataFrame(dict(dtype=df.dtypes.astype(str), missing=df.isna().sum(),
                      unknown=df.eq('unknown').sum())).to_csv(tables/'data_understanding.csv')
    pd.Series(y.ravel()).value_counts().rename_axis('class').to_csv(tables/'class_balance.csv')
    # Detect extreme numerical records with the IQR rule; do not delete them.
    rows = []
    for c in NUMERIC:
        q1,q3 = df[c].quantile([.25,.75]); iqr=q3-q1
        rows.append(dict(column=c, minimum=df[c].min(), maximum=df[c].max(),
            outliers=int(((df[c]<q1-1.5*iqr)|(df[c]>q3+1.5*iqr)).sum())))
    pd.DataFrame(rows).to_csv(tables/'outliers.csv',index=False)
    df[NUMERIC].hist(bins=30,figsize=(10,7)); save_plot(plots/'distribution_before.png')


def plot_distribution_after(df, tables, plots):
    """Show numerical features AFTER preprocessing and Min-Max normalisation.
    Uses the same fit_preprocessor/transform as the model (development rows only).
    balance, campaign, pdays and previous are log-transformed before scaling."""
    pre = fit_preprocessor(df)
    scaled = pd.DataFrame(transform(df, pre)[:, :len(NUMERIC)], columns=NUMERIC)
    before = df[NUMERIC].apply(pd.to_numeric, errors='coerce')
    pd.DataFrame(dict(min_before=before.min(), max_before=before.max(), mean_before=before.mean(),
                      min_after=scaled.min(), max_after=scaled.max(), mean_after=scaled.mean())
                 ).rename_axis('column').to_csv(tables/'normalisation_summary.csv')
    scaled.hist(bins=30, figsize=(10, 7))
    plt.suptitle('Numerical features after Min-Max normalisation [0, 1]')
    save_plot(plots/'distribution_after.png')


# ==================== 4. DATA PREPROCESSING ====================
def engineer(df):
    # Use explicit features: duration is excluded because it is known AFTER a call.
    x = df[NUMERIC+BINARY+CATEGORICAL].copy()
    for c in NUMERIC:
        x[c] = pd.to_numeric(x[c],errors='coerce')
    # pdays=-1 means never contacted. Preserve that information in a binary flag.
    x['previously_contacted'] = np.where(x.pdays.isna(),np.nan,(x.pdays!=-1).astype(float))
    x['pdays'] = x.pdays.replace(-1,0)
    # Reduce skew without discarding legitimate extreme observations.
    for c in ['campaign','previous','pdays']:
        x[c] = np.log1p(x[c].where(x[c]>=0))
    x['balance'] = np.sign(x.balance)*np.log1p(np.abs(x.balance))
    for c in BINARY:
        x[c] = x[c].astype(str).str.strip().str.lower().map({'no':0,'yes':1})
    # Unknown is a separate category, not automatically a missing numerical value.
    for c in CATEGORICAL:
        x[c] = x[c].fillna('unknown').astype(str).str.strip().str.lower()
    return x


def fit_preprocessor(df):
    """Learn medians, Min-Max scaling and one-hot columns on fitting rows ONLY."""
    x = engineer(df)
    cols = NUMERIC+BINARY+['previously_contacted']
    medians = x[cols].median().fillna(0).to_numpy(dtype=float)
    a = x[cols].fillna(dict(zip(cols,medians))).to_numpy(dtype=float)
    lo = a[:,:len(NUMERIC)].min(axis=0)
    span = a[:,:len(NUMERIC)].max(axis=0)-lo
    span[span==0]=1
    categories = {c:sorted(set(x[c])) for c in CATEGORICAL}
    features = cols+[f'{c}_{v}' for c in CATEGORICAL for v in categories[c]]
    return dict(cols=cols, medians=medians.tolist(), minimum=lo.tolist(),
                span=span.tolist(), categories=categories, features=features)


def transform(df, pre):
    """Reuse fitted settings; never learn new settings from validation/test."""
    x=engineer(df)
    a=x[pre['cols']].fillna(dict(zip(pre['cols'],pre['medians']))).to_numpy(dtype=float)
    # Scale numeric attributes only; binary and one-hot columns remain 0/1.
    # Values outside the fitting range may legitimately fall outside [0,1].
    a[:,:len(NUMERIC)] = (a[:,:len(NUMERIC)]-np.array(pre['minimum']))/np.array(pre['span'])
    blocks=[a]
    for c in CATEGORICAL:
        # Unknown/unseen categories without a fitted column become all-zero blocks.
        blocks.append((x[c].to_numpy()[:,None]==np.array(pre['categories'][c])[None,:]).astype(float))
    return np.ascontiguousarray(np.concatenate(blocks,axis=1))


def oversample(X,y,ratio=1.0,seed=SEED):
    """Duplicate minority rows only in training; keep validation/test natural.
    0 = no oversampling; 0.5 = one minority per two majority; 1 = equal counts.
    Never discard original records. Record actual ratio in experiment outputs.
    """
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(y.ravel()==k) for k in [0,1]]
    if min(map(len,groups))==0: raise ValueError('Both classes required.')
    minority,majority=sorted(groups,key=len)
    n=max(0,round(len(majority)*ratio)-len(minority))
    ids=rng.permutation(np.concatenate([*groups,rng.choice(minority,n,replace=True)]))
    return X[ids],y[ids]


def prepare(df,y,fit_ids,val_ids=None,ratio=1.0,seed=SEED):
    # Learn preprocessing BEFORE oversampling, using fitting rows only.
    pre=fit_preprocessor(df.iloc[fit_ids])
    X,Y=transform(df.iloc[fit_ids],pre),y[fit_ids]
    Xb,Yb=oversample(X,Y,ratio,seed)
    val=None if val_ids is None else (transform(df.iloc[val_ids],pre),y[val_ids])
    return pre,X,Y,Xb,Yb,val


# ==================== 5. BPNN: INITIALIZATION AND FORWARD PASS ====================
def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-500,500)))


def activate(z,name):
    if name=='sigmoid': return sigmoid(z)
    if name=='tanh': return np.tanh(z)
    if name=='relu': return np.maximum(0,z)
    raise ValueError(name)


def derivative(z,a,name):
    # Derivatives used in backpropagation through the hidden layers.
    if name=='sigmoid': return a*(1-a)
    if name=='tanh': return 1-a*a
    if name=='relu': return (z>0).astype(float)
    raise ValueError(name)


def initialize(n_input,cfg,seed=SEED):
    """Use the same seed and variance rule (1/fan-in) for every experiment."""
    rng=np.random.default_rng(seed)
    sizes=[n_input]+[cfg['hidden_neurons']]*cfg['hidden_layers']+[1]
    p={}
    for i,(n_in,n_out) in enumerate(zip(sizes[:-1],sizes[1:]),1):
        p[f'W{i}']=rng.normal(0,np.sqrt(1/n_in),(n_in,n_out))
        p[f'b{i}']=np.zeros((1,n_out))
    return p


def forward(X,p,cfg):
    """Z = A_previous @ W + b; A = activation(Z). Output always sigmoid."""
    A,Z=[X],[]
    L=cfg['hidden_layers']+1
    for i in range(1,L+1):
        z=A[-1]@p[f'W{i}']+p[f'b{i}']
        Z.append(z); A.append(activate(z,cfg['activation'] if i<L else 'sigmoid'))
    return A,Z


def bce(y,z):
    # Numerically stable binary cross-entropy calculated from output logits.
    return np.logaddexp(0,z)-y*z


# ==================== 6. BPNN: BACKPROPAGATION AND OPTIMIZERS ====================
def backward(y,A,Z,p,cfg):
    """Calculate every gradient manually using the chain rule."""
    L=cfg['hidden_layers']+1
    delta=(A[-1]-y)/len(y)  # Sigmoid + BCE output gradient.
    g={}
    for i in range(L,0,-1):
        g[f'W{i}']=A[i-1].T@delta
        g[f'b{i}']=delta.sum(axis=0,keepdims=True)
        if i>1:
            delta=(delta@p[f'W{i}'].T)*derivative(Z[i-2],A[i-1],cfg['activation'])
    # L2: objective = mean(BCE) + lambda/2 * sum(W**2).
    # Derivative = lambda * W. Biases are not penalized.
    for k in p:
        if k.startswith('W'):
            g[k] += cfg['l2_lambda'] * p[k]
    return g


def l2_penalty(p,cfg):
    return .5*cfg['l2_lambda']*sum(float(np.sum(v*v)) for k,v in p.items() if k.startswith('W'))


def optimizer_state(p):
    # Reset momentum/Adam memory at the start of EACH experiment.
    return dict(t=0,m={k:np.zeros_like(v) for k,v in p.items()},v={k:np.zeros_like(v) for k,v in p.items()})


def update(p,g,state,cfg):
    """Manual SGD, momentum and Adam updates. No ML framework is used."""
    state['t']+=1; t=state['t']; lr=cfg['learning_rate']; opt=cfg['optimizer']
    for k in p:
        if opt=='sgd':
            direction=g[k]
        elif opt=='momentum':
            state['m'][k]=MOMENTUM*state['m'][k]+g[k]
            direction=state['m'][k]
        elif opt=='adam':
            state['m'][k]=BETA1*state['m'][k]+(1-BETA1)*g[k]
            state['v'][k]=BETA2*state['v'][k]+(1-BETA2)*g[k]**2
            mhat=state['m'][k]/(1-BETA1**t); vhat=state['v'][k]/(1-BETA2**t)
            direction=mhat/(np.sqrt(vhat)+EPS)
        else: raise ValueError(opt)
        p[k]-=lr*direction


# ==================== 7. METRICS AND TRAINING ====================
def divide(a,b): return a/b if b else 0.0


def evaluate_scores(y,prob,logits,threshold=THRESHOLD):
    """Metrics on natural class distribution; both BCE losses exclude L2."""
    if not np.isfinite(logits).all(): raise FloatingPointError('Non-finite model output')
    pred=(prob>=threshold).astype(int)
    tn=int(((pred==0)&(y==0)).sum()); fp=int(((pred==1)&(y==0)).sum())
    fn=int(((pred==0)&(y==1)).sum()); tp=int(((pred==1)&(y==1)).sum())
    pr,re=divide(tp,tp+fp),divide(tp,tp+fn)
    loss=bce(y,logits)
    # Balanced BCE assigns equal importance to both classes, consistent with oversampling.
    balanced=(loss[y==0].mean()+loss[y==1].mean())/2
    return dict(Accuracy=(tn+tp)/len(y),Precision=pr,Recall=re,F1=divide(2*pr*re,pr+re),
                Loss=float(loss.mean()),Balanced_loss=float(balanced),TN=tn,FP=fp,FN=fn,TP=tp,
                Specificity=divide(tn,tn+fp),Balanced_accuracy=(re+divide(tn,tn+fp))/2)


def evaluate(X,y,p,cfg,threshold=THRESHOLD):
    A,Z=forward(X,p,cfg)
    return evaluate_scores(y,A[-1],Z[-1],threshold)


def train(data,cfg,final=False,seed=SEED):
    """Train fresh weights for every trial; save train/validation metrics each epoch."""
    pre,X,y,Xb,yb,val=data
    p=initialize(X.shape[1],cfg,seed); state=optimizer_state(p)
    rng=np.random.default_rng(seed); history=[]; reason='epoch_limit'
    for epoch in range(1,cfg['epochs']+1):
        order=rng.permutation(len(Xb))
        for start in range(0,len(order),cfg['batch_size']):
            ids=order[start:start+cfg['batch_size']]
            A,Z=forward(Xb[ids],p,cfg)              # 1. Forward propagation
            g=backward(yb[ids],A,Z,p,cfg)           # 2. Backpropagation
            update(p,g,state,cfg)                   # 3. Update weights and biases
        if not all(np.isfinite(v).all() for v in p.values()):
            raise FloatingPointError('Unstable weights')
        tm=evaluate(X,y,p,cfg)
        row={'Epoch':epoch,'L2_penalty':l2_penalty(p,cfg),**{f'Train_{k}':v for k,v in tm.items()}}
        if val is not None:
            vm=evaluate(*val,p,cfg)
            row.update({f'Val_{k}':v for k,v in vm.items()})
        history.append(row)
        # Only final training uses the maximum-error stopping condition.
        if final and tm['Balanced_loss']<=MAX_ERROR:
            reason='maximum_error_reached'; break
    return p,pd.DataFrame(history),reason


def gradient_check(data,tables):
    """Check manual derivatives against finite differences for every layer."""
    X,y=data[3][:32],data[4][:32]; rows=[]
    for act in ['sigmoid','tanh','relu']:
        cfg={**BASELINE,'hidden_neurons':5,'hidden_layers':2,'activation':act,'l2_lambda':0.001}
        p=initialize(X.shape[1],cfg)
        # ReLU is non-differentiable at zero. Offset the demonstration biases
        # only (not the training initialization) to avoid finite differences at a kink.
        if act == 'relu':
            for i in range(1, cfg['hidden_layers'] + 1):
                p[f'b{i}'] += 0.037
        A,Z=forward(X,p,cfg); g=backward(y,A,Z,p,cfg)
        for k in p:
            old=p[k][0,0]; eps=1e-5
            p[k][0,0]=old+eps; plus=bce(y,forward(X,p,cfg)[1][-1]).mean()+l2_penalty(p,cfg)
            p[k][0,0]=old-eps; minus=bce(y,forward(X,p,cfg)[1][-1]).mean()+l2_penalty(p,cfg)
            p[k][0,0]=old; numeric=(plus-minus)/(2*eps)
            error=abs(g[k][0,0]-numeric)
            rows.append(dict(Activation=act,Parameter=k,Analytical=g[k][0,0],Numerical=numeric,Absolute_error=error,Passed=error<1e-5))
        before=bce(y,Z[-1]).mean()+l2_penalty(p,cfg)
        update(p,g,optimizer_state(p),{**cfg,'learning_rate':.01})
        after=bce(y,forward(X,p,cfg)[1][-1]).mean()+l2_penalty(p,cfg)
        print(f'Gradient demonstration {act}: {before:.6f} -> {after:.6f}',flush=True)
    report=pd.DataFrame(rows); report.to_csv(tables/'gradient_check.csv',index=False)
    assert report.Passed.all(), 'Gradient check failed'


# ==================== 8. PHASE 1: SEQUENTIAL HYPERPARAMETER TUNING ====================
def score_key(row):
    # Highest positive-class validation F1, then lowest balanced loss, then accuracy.
    # F1 is important because the Bank Marketing dataset is heavily imbalanced.
    return row['Val_F1'],-row['Val_Balanced_loss'],row['Val_Accuracy']


def stage_plot(rows,factor,stage,plots):
    t=pd.DataFrame(rows); t=t[t.Status=='ok']; x=np.arange(len(t))
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot(x,t.Val_F1,'o-',label='Validation F1'); ax[0].plot(x,t.Val_Accuracy,'s--',label='Validation accuracy')
    ax[1].plot(x,t.Train_Balanced_loss,'o-',label='Training loss'); ax[1].plot(x,t.Val_Balanced_loss,'s--',label='Validation loss')
    ax[0].set_ylabel('Score'); ax[1].set_ylabel('Balanced BCE')
    for a in ax:
        a.set_xticks(x,t[factor].astype(str),rotation=25); a.set_xlabel(factor); a.legend(); a.grid(alpha=.2)
    fig.suptitle(f'Experiment {stage}: effect of {factor}'); save_plot(plots/f'effect_{factor}.png')


def history_plot(h,metric,path,title):
    plt.figure(figsize=(8,4.5)); plt.plot(h.Epoch,h[f'Train_{metric}'],label='Training')
    if f'Val_{metric}' in h: plt.plot(h.Epoch,h[f'Val_{metric}'],label='Validation')
    plt.xlabel('Epoch'); plt.ylabel(metric); plt.title(title); plt.legend(); plt.grid(alpha=.2); save_plot(path)


def tune(df,y,pool,val_ids,tables,plots,smoke):
    cfg=BASELINE.copy(); results=[]; winners=[]; cache={}; histories={}; schema=None
    for stage,factor,values,objective in STAGES:
        print(f'\nEXPERIMENT {stage}: {objective}\nStarting configuration: {cfg}',flush=True)
        stage_rows=[]; stage_weights={}
        for value in values:
            # IMPORTANT: do not update cfg inside this loop. Only change ONE factor.
            trial={**cfg,factor:value}
            assert all(trial[k]==cfg[k] for k in cfg if k!=factor)
            fraction=trial['train_fraction']
            cache_key=(fraction,trial['oversampling_ratio'])
            if cache_key not in cache:
                ids=nested_subset(pool,y,fraction)
                assert not np.intersect1d(ids,val_ids).size
                cache[cache_key]=prepare(df,y,ids,val_ids,ratio=trial['oversampling_ratio'])
            data=cache[cache_key]
            # Verify input architecture remains constant across the training-size trials.
            if schema is None: schema=data[0]['features']
            elif schema!=data[0]['features'] and not smoke: raise ValueError('Feature schema changed between training subsets.')
            num=len(results)+1
            # Smoke test is a functional check only; deliberately uses two epochs.
            executed={**trial,'epochs':min(trial['epochs'],2)} if smoke else trial
            row=dict(Experiment=num,Stage=stage,Objective=objective,Manipulated_variable=factor,
                Manipulated_value=value,Controlled_variables=json.dumps({k:v for k,v in trial.items() if k!=factor}),
                **trial,Input_nodes=data[1].shape[1],Fit_rows=len(data[1]),Oversampled_rows=len(data[3]),
                Validation_rows=len(val_ids),Seed=SEED,Threshold=THRESHOLD,Output_activation='sigmoid',
                Actual_minority_majority_ratio=min(np.sum(data[4]==0),np.sum(data[4]==1))/max(np.sum(data[4]==0),np.sum(data[4]==1)),
                Architecture='-'.join(map(str,[data[1].shape[1]]+[trial['hidden_neurons']]*trial['hidden_layers']+[1])),
                Mode='smoke' if smoke else 'full',Status='ok',Actual_epochs=0)
            try:
                weights,h,_=train(data,executed)
                stage_weights[num]=weights
                row.update(h.iloc[-1].drop('Epoch').to_dict()); row['Actual_epochs']=len(h)
                histories[num]=h; h.to_csv(tables/f'history_{num:02d}.csv',index=False)
                print(f"Run {num:02d} | {factor}={value} | F1={row['Val_F1']:.4f} | loss={row['Val_Balanced_loss']:.4f}",flush=True)
            except FloatingPointError as exc:
                # An unstable candidate is a meaningful result, not a reason to hide it.
                row.update(Status='failed',Error=str(exc)); print(f'Run {num}: {exc}',flush=True)
            results.append(row); stage_rows.append(row)
            pd.DataFrame(results).to_csv(tables/'all_experiments.csv',index=False)
        valid=[r for r in stage_rows if r['Status']=='ok']
        if not valid: raise RuntimeError(f'All runs failed in stage {stage}')
        winner=max(valid,key=score_key)
        # Lock only the winning factor for the next stage.
        cfg[factor]=winner[factor]; winners.append(winner)
        winning_weights=stage_weights[winner['Experiment']]
        pd.DataFrame(stage_rows).to_csv(tables/f'experiment_{stage}_{factor}.csv',index=False)
        pd.DataFrame(winners).to_csv(tables/'stage_winners.csv',index=False)
        stage_plot(stage_rows,factor,stage,plots)
        print(f'WINNER {stage}: {factor}={cfg[factor]}',flush=True)
    assert len(results)==N_RUNS
    table=pd.DataFrame(results); table.to_csv(tables/'executed_configurations.csv',index=False)
    valid=table[table.Status=='ok']
    ranking=valid.sort_values(['Val_Accuracy','Val_F1','Val_Balanced_loss'],ascending=[False,False,True])
    ranking.to_csv(tables/'ranking_by_accuracy.csv',index=False)
    ranking.head(5).to_csv(tables/'top_5_by_accuracy.csv',index=False)
    valid.sort_values(['Val_F1','Val_Balanced_loss','Val_Accuracy'],ascending=[False,True,False]).head(5).to_csv(tables/'top_5_by_f1.csv',index=False)
    pd.DataFrame([cfg]).to_csv(tables/'best_configuration.csv',index=False)
    # Plot the selected run and longest epoch trial to diagnose overfitting.
    h=histories[winners[-1]['Experiment']]
    history_plot(h,'Balanced_loss',plots/'loss_curve.png','Selected model: loss vs epochs')
    history_plot(h,'Accuracy',plots/'accuracy_curve.png','Selected model: accuracy vs epochs')
    longest=max([r for r in results if r['Stage']=='J' and r['Status']=='ok'],key=lambda r:r['epochs'])
    h=histories[longest['Experiment']]; history_plot(h,'Balanced_loss',plots/'overfitting_analysis.png','Longest epoch trial')
    low=h.loc[h.Val_Balanced_loss.idxmin()]; end=h.iloc[-1]
    # A rising validation loss together with falling training loss flags possible
    # overfitting. Inspect the full curve for sustained divergence before concluding.
    pd.DataFrame([dict(Run=longest['Experiment'],Minimum_loss_epoch=int(low.Epoch),
        Minimum_validation_loss=low.Val_Balanced_loss,Last_validation_loss=end.Val_Balanced_loss,
        Training_loss_at_minimum=low.Train_Balanced_loss,Last_training_loss=end.Train_Balanced_loss,
        Possible_overfitting=bool(end.Val_Balanced_loss>low.Val_Balanced_loss+1e-4 and end.Train_Balanced_loss<low.Train_Balanced_loss))]).to_csv(tables/'overfitting_summary.csv',index=False)
    # Count actual unique parameter vectors; do not inflate experiment counts.
    unique=table[list(BASELINE)].drop_duplicates().shape[0]
    pd.DataFrame([dict(Training_runs=len(table),Successful_runs=len(valid),
        Unique_planned_configurations=unique,Repeated_control_runs=len(table)-unique,
        Unique_successful_configurations=valid[list(BASELINE)].drop_duplicates().shape[0])]).to_csv(tables/'experiment_counts.csv',index=False)
    print(f'Training runs={len(table)}; distinct planned configurations={unique}',flush=True)
    return cfg,winning_weights,cache[(cfg['train_fraction'],cfg['oversampling_ratio'])]


# ==================== 9. THRESHOLD AND GENERALIZATION CHECKS ====================
def threshold_metrics(y, prob, logits, threshold):
    """Evaluate a decision threshold without changing weights or training."""
    result = evaluate_scores(y, prob, logits, threshold)
    # Gap between the proportion of actual Yes and actual No classified correctly.
    # A smaller gap means more equal recognition rates, not necessarily better accuracy.
    result['Recall_specificity_gap'] = abs(result['Recall'] - result['Specificity'])
    return result


def tune_threshold(data, p, cfg, tables, plots):
    """Two decision rules for the SAME trained model, selected on validation only.

    Rule 1 (best_f1): maximize positive-class F1.
    Rule 2 (balanced): minimize |sensitivity - specificity|; if tied, prefer
    higher balanced accuracy then higher F1. Neither rule uses test labels.
    The fixed 0.5 decision rule is also kept as a reference.
    """
    X, y = data[-1]
    A, Z = forward(X, p, cfg)
    rows = [dict(Threshold=t, **threshold_metrics(y,A[-1],Z[-1],t))
            for t in THRESHOLD_VALUES]
    best_f1 = max(rows, key=lambda r:(r['F1'],r['Precision'],-abs(r['Threshold']-.5)))
    balanced = min(rows, key=lambda r:(round(r['Recall_specificity_gap'],12),
                                       -r['Balanced_accuracy'],-r['F1'],
                                       abs(r['Threshold']-.5)))
    baseline = next(r for r in rows if r['Threshold'] == THRESHOLD)
    table = pd.DataFrame(rows)
    table.to_csv(tables/'threshold_experiments.csv',index=False)
    selected = {'best_f1':best_f1,'balanced':balanced,'fixed_0_5':baseline}
    chosen = {name:row['Threshold'] for name,row in selected.items()}
    pd.DataFrame([dict(Rule=name,Selection_set='Validation',**row)
                  for name,row in selected.items()]).to_csv(tables/'selected_thresholds.csv',index=False)
    # Preserve the original filename for existing report/coding workflows.
    pd.DataFrame([best_f1]).to_csv(tables/'selected_threshold.csv',index=False)
    plt.figure(figsize=(9,5))
    for metric in ['F1','Precision','Recall','Specificity','Accuracy','Balanced_accuracy']:
        plt.plot(table.Threshold,table[metric],label=metric)
    plt.axvline(chosen['best_f1'],ls='--',color='darkgreen',label='Best F1 threshold')
    plt.axvline(chosen['balanced'],ls=':',color='purple',label='Balanced threshold')
    plt.xlabel('Decision threshold'); plt.ylabel('Validation score')
    plt.legend(ncol=2); plt.title('Threshold selection (validation only)')
    save_plot(plots/'effect_threshold.png')
    print("\nTHRESHOLD SELECTION (validation only; no additional training runs)",flush=True)
    print(pd.DataFrame([dict(Rule=name,**row) for name,row in selected.items()])
          [['Rule','Threshold','Accuracy','F1','Recall','Specificity',
            'Balanced_accuracy','Recall_specificity_gap']].to_string(index=False),flush=True)
    return chosen


def stratified_folds(y,k=3):
    """Make disjoint validation folds, preserving class proportions using NumPy."""
    rng=np.random.default_rng(SEED)
    parts=[np.array_split(rng.permutation(np.flatnonzero(y.ravel()==label)),k) for label in [0,1]]
    for i in range(k):
        val=rng.permutation(np.concatenate([part[i] for part in parts]))
        yield np.setdiff1d(np.arange(len(y)),val),val


def verify_generalization(df,y,dev,pool,val,cfg,thresholds,tables,plots,smoke):
    """Post-selection stability checks, NOT independent estimates of tuning.
    Development data influenced configuration selection. These checks do not
    change settings. Nested CV or independent data is needed for stronger evidence.
    """
    executed={**cfg,'epochs':min(cfg['epochs'],2)} if smoke else cfg
    threshold=thresholds['best_f1']
    fit=nested_subset(pool,y,cfg['train_fraction']); rows=[]; rule_rows=[]
    # Same records and configuration; only RNG seed changes.
    for seed in CHECK_SEEDS:
        data=prepare(df,y,fit,val,ratio=cfg['oversampling_ratio'],seed=seed)
        p,h,_=train(data,executed,seed=seed)
        row=dict(Seed=seed,Fit_rows=len(fit),Validation_rows=len(val),Actual_epochs=len(h),
                 **evaluate(*data[-1],p,cfg,threshold))
        rows.append(row); print(f"Seed check {seed}: F1={row['F1']:.4f}",flush=True)
        # The same trained weights are used for all rules, so no extra training.
        Xv,Yv=data[-1]; A,Z=forward(Xv,p,cfg)
        for name,t in thresholds.items():
            rule_rows.append(dict(Check='Seed sensitivity',Run=seed,Rule=name,
                Threshold=t,**threshold_metrics(Yv,A[-1],Z[-1],t)))
    seeds=pd.DataFrame(rows); seeds.to_csv(tables/'seed_verification.csv',index=False)
    rows=[]
    # Fit preprocessing separately in each fold. Use all fold training rows
    # (as in final refitting); threshold remains locked.
    for i,(a,b) in enumerate(stratified_folds(y[dev]),1):
        fit_ids,val_ids=dev[a],dev[b]
        assert not np.intersect1d(fit_ids,val_ids).size
        data=prepare(df,y,fit_ids,val_ids,ratio=cfg['oversampling_ratio'])
        p,h,_=train(data,executed)
        tr=evaluate(data[1],data[2],p,cfg,threshold); va=evaluate(*data[-1],p,cfg,threshold)
        row=dict(Fold=i,Fit_rows=len(fit_ids),Validation_rows=len(val_ids),Actual_epochs=len(h),
            Train_F1=tr['F1'],Train_Loss=tr['Loss'],Train_Balanced_loss=tr['Balanced_loss'],**va)
        rows.append(row); print(f"CV fold {i}: F1={row['F1']:.4f}",flush=True)
        Xv,Yv=data[-1]; A,Z=forward(Xv,p,cfg)
        for name,t in thresholds.items():
            rule_rows.append(dict(Check='Post-selection CV',Run=i,Rule=name,
                Threshold=t,**threshold_metrics(Yv,A[-1],Z[-1],t)))
    folds=pd.DataFrame(rows); folds.to_csv(tables/'cross_validation.csv',index=False)
    rule_table=pd.DataFrame(rule_rows)
    rule_table.to_csv(tables/'threshold_stability_checks.csv',index=False)
    metrics=['Accuracy','Precision','Recall','Specificity','F1',
             'Balanced_accuracy','Recall_specificity_gap']
    rule_table.groupby(['Check','Rule'])[metrics].agg(['mean','std']).to_csv(
        tables/'threshold_stability_summary.csv')
    summary=[]
    for label,t in [('Seed sensitivity',seeds),('Post-selection CV',folds)]:
        for metric in ['Accuracy','Precision','Recall','F1','Balanced_accuracy','Loss','Balanced_loss']:
            summary.append(dict(Check=label,Metric=metric,Mean=t[metric].mean(),SD=t[metric].std(ddof=1)))
    pd.DataFrame(summary).to_csv(tables/'generalization_summary.csv',index=False)
    plt.figure(figsize=(7,4)); plt.plot(folds.Fold,folds.Train_F1,'o-',label='Training F1')
    plt.plot(folds.Fold,folds.F1,'s--',label='Fold validation F1'); plt.xticks(folds.Fold)
    plt.xlabel('Fold'); plt.ylabel('F1-score'); plt.legend(); plt.title('Post-selection CV stability check')
    save_plot(plots/'cross_validation_f1.png')


# ==================== 10. PHASE 2: FINAL REFIT AND TESTING ====================
def predict_saved(model_file,new_df,rule="best_f1"):
    """Load weights and preprocessing for future predictions, without pickle."""
    with np.load(model_file,allow_pickle=False) as f:
        cfg=json.loads(f['config_json'].item()); pre=json.loads(f['preprocessing_json'].item())
        p={k:f[k] for k in f.files if k.startswith(('W','b'))}
        threshold=float(f['threshold'])
        if 'thresholds_json' in f.files:
            threshold=float(json.loads(f['thresholds_json'].item())[rule])
        elif rule != 'best_f1':
            raise ValueError('This older model contains only one saved threshold.')
    # Oversampling means sigmoid scores need not be calibrated probabilities.
    return np.where(forward(transform(new_df,pre),p,cfg)[0][-1].ravel()>=threshold,'yes','no')


def save_confusion_outputs(scores, name, threshold, tables, plots):
    """Save counts and row-normalized percentages for a decision rule."""
    tn,fp,fn,tp=[scores[k] for k in ['TN','FP','FN','TP']]
    cm=np.array([[tn,fp],[fn,tp]])
    # Divide each cell by its ACTUAL class total (row-wise normalization).
    # This makes the two diagonal percentages comparable despite imbalance.
    sums=cm.sum(axis=1,keepdims=True)
    pct=np.divide(cm,sums,out=np.zeros_like(cm,dtype=float),where=sums!=0)*100
    labels=dict(index=['actual_no','actual_yes'],columns=['predicted_no','predicted_yes'])
    pd.DataFrame(cm,**labels).to_csv(tables/f'confusion_matrix_{name}.csv')
    pd.DataFrame(pct,**labels).to_csv(tables/f'confusion_matrix_{name}_normalized_pct.csv')
    report=[]
    for label,t,fpos,fneg,support in [('no',tn,fn,fp,tn+fp),('yes',tp,fp,fn,tp+fn)]:
        pr,re=divide(t,t+fpos),divide(t,t+fneg)
        report.append(dict(Class=label,Precision=pr,Recall=re,F1=divide(2*pr*re,pr+re),Support=support))
    pd.DataFrame(report).to_csv(tables/f'classification_report_{name}.csv',index=False)
    # Count matrix plus normalized matrix with integer counts in parentheses.
    for normalized in [False,True]:
        values=pct if normalized else cm
        fig,ax=plt.subplots(figsize=(5.3,4.4))
        ax.imshow(values,cmap='Blues',vmin=0,vmax=100 if normalized else max(1,cm.max()))
        for i in range(2):
            for j in range(2):
                label=f'{pct[i,j]:.1f}%\n({cm[i,j]:,})' if normalized else f'{cm[i,j]:,}'
                ax.text(j,i,label,ha='center',va='center',fontsize=13,
                        color='white' if values[i,j]>(50 if normalized else cm.max()/2) else '#14304a')
        ax.set_xticks([0,1],['No','Yes']); ax.set_yticks([0,1],['No','Yes'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        ax.set_title(f"Test set — {name.replace('_',' ')}\nThreshold = {threshold:.3f}")
        suffix='_normalized' if normalized else ''
        save_plot(plots/f'confusion_matrix_{name}{suffix}.png')
    return cm,pct


def final_evaluation(df,y,dev,test,cfg,thresholds,tables,plots,root,smoke,skip_test=False):
    # Same original training policy: refit ONE final model on all development
    # records, then apply all locked decision rules to the SAME model scores.
    # Refitting may shift calibration, so equal validation recalls do not
    # guarantee equal testing recalls. Never adjust thresholds using test labels.
    data=prepare(df,y,dev,ratio=cfg['oversampling_ratio']); pre,X,Y=data[:3]
    executed={**cfg,'epochs':min(cfg['epochs'],2)} if smoke else cfg
    p,h,reason=train(data,executed,final=True)
    h.to_csv(tables/'final_training_history.csv',index=False)
    pd.DataFrame([dict(Selected_epochs=cfg['epochs'],Actual_epochs=len(h),Maximum_error=MAX_ERROR,
        Stop_reason=reason,Final_training_rows=len(dev),Final_test_rows=len(test),Input_nodes=X.shape[1])]).to_csv(tables/'final_training_settings.csv',index=False)
    history_plot(h,'Balanced_loss',plots/'final_training_loss.png','Final refit: training loss')
    # One saved model, three prediction rules. Default remains the best-F1 rule.
    model=root/'bpnn_bank_model.npz'
    np.savez_compressed(model,**p,config_json=json.dumps(cfg),preprocessing_json=json.dumps(pre),
                        threshold=thresholds['best_f1'],thresholds_json=json.dumps(thresholds))
    pd.DataFrame({'Feature':pre['features']}).to_csv(tables/'final_input_features.csv',index=False)
    train_A,train_Z=forward(X,p,cfg)
    check=df.iloc[dev[:16]]
    check_scores=forward(transform(check,pre),p,cfg)[0][-1].ravel()
    for name,t in thresholds.items():
        expected=np.where(check_scores>=t,'yes','no')
        assert np.array_equal(predict_saved(model,check,name),expected)
    rows=[dict(Rule=name,Set='Training',Threshold=t,
               **threshold_metrics(Y,train_A[-1],train_Z[-1],t))
          for name,t in thresholds.items()]
    if not skip_test:
        print('NOTE: original holdout was evaluated in the earlier project version.',flush=True)
        Xt=transform(df.iloc[test],pre); Yt=y[test]
        # Compute the holdout scores ONCE. Apply previously fixed thresholds;
        # do not compare test scores to choose a new threshold.
        A,Z=forward(Xt,p,cfg)
        matrices={}
        for name,t in thresholds.items():
            result=threshold_metrics(Yt,A[-1],Z[-1],t)
            assert sum(result[k] for k in ['TN','FP','FN','TP'])==len(test)
            rows.append(dict(Rule=name,Set='Testing',Threshold=t,**result))
            matrices[name]=save_confusion_outputs(result,name,t,tables,plots)
        # Compatibility output names refer to the best-F1 decision rule.
        from shutil import copyfile
        copyfile(tables/'confusion_matrix_best_f1.csv',tables/'confusion_matrix.csv')
        copyfile(tables/'classification_report_best_f1.csv',tables/'classification_report.csv')
        copyfile(plots/'confusion_matrix_best_f1.png',plots/'confusion_matrix.png')
        copyfile(plots/'confusion_matrix_best_f1_normalized.png',plots/'confusion_matrix_normalized.png')
        # Side-by-side normalized matrices: identical color scale (0–100%).
        fig,axes=plt.subplots(1,2,figsize=(10,4.5))
        for ax,name in zip(axes,['best_f1','balanced']):
            cm,pct=matrices[name]
            ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
            for i in range(2):
                for j in range(2):
                    ax.text(j,i,f'{pct[i,j]:.1f}%\n({cm[i,j]:,})',ha='center',va='center',
                            fontsize=12,color='white' if pct[i,j]>50 else '#14304a')
            ax.set_xticks([0,1],['No','Yes']); ax.set_yticks([0,1],['No','Yes'])
            ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
            ax.set_title(f"{name.replace('_',' ').title()} — threshold {thresholds[name]:.3f}")
        fig.suptitle('Test set: normalized confusion matrix comparison')
        save_plot(plots/'confusion_matrix_comparison.png')
        testing=next(r for r in rows if r['Rule']=='best_f1' and r['Set']=='Testing')
        pd.DataFrame([dict(Model='Always predict no',Accuracy=(testing['TN']+testing['FP'])/len(test),
                           Precision=0.0,Recall=0.0,F1=0.0)]).to_csv(tables/'majority_baseline.csv',index=False)
    else:
        print('Final model saved; holdout evaluation skipped.',flush=True)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(tables/'threshold_comparison.csv',index=False)
    metrics[metrics.Rule=='best_f1'].drop(columns='Rule').to_csv(tables/'final_results.csv',index=False)
    print('\nFINAL CONFIGURATION:',cfg,flush=True)
    print('LOCKED THRESHOLDS:',thresholds,flush=True)
    print(metrics[['Rule','Set','Threshold','Accuracy','Precision','Recall','Specificity','F1',
                  'Balanced_accuracy','Recall_specificity_gap','TN','FP','FN','TP']].to_string(index=False),flush=True)


# Reuse a completed OFAT run without repeating the 55 training trials.
# The previous best_configuration.csv stores settings, not the validation-model
# weights. Recreate THAT model on its original fitting subset before threshold
# selection; never tune a threshold on the validation rows of a full-data refit.
def reuse_completed_search(folder,df,y,pool,val,tables,smoke):
    previous=pd.read_csv(folder/'best_configuration.csv')
    trials=pd.read_csv(folder/'all_experiments.csv')
    winners=pd.read_csv(folder/'stage_winners.csv')
    expected_mode='smoke' if smoke else 'full'
    if (len(previous)!=1 or len(trials)!=N_RUNS or
            len(winners)!=len(STAGES) or set(trials['Mode'])!={expected_mode} or
            list(winners['Stage'])!=[stage[0] for stage in STAGES]):
        raise ValueError('Reuse requires a completed 55-run search of the same mode.')
    # Ignore any old decision threshold. Only the validation-selected training
    # hyperparameters are reused; all new thresholds are selected afresh.
    cfg={key:type(default)(previous.iloc[0][key]) for key,default in BASELINE.items()}
    for _,factor,values,_ in STAGES:
        if cfg[factor] not in values or cfg[factor]!=winners.iloc[-1][factor]:
            raise ValueError(f'Previous selected configuration does not match Stage J: {factor}')
    fit=nested_subset(pool,y,cfg['train_fraction'])
    data=prepare(df,y,fit,val,ratio=cfg['oversampling_ratio'])
    executed={**cfg,'epochs':min(cfg['epochs'],2)} if smoke else cfg
    weights,history,_=train(data,executed)
    history.to_csv(tables/'recreated_validation_model_history.csv',index=False)
    pd.DataFrame([dict(Source=str(folder.resolve()),Previous_trials=len(trials),
        Previous_distinct_configurations=trials[list(BASELINE)].drop_duplicates().shape[0],
        Search_repeated=False,Recreated_validation_model=True,
        Previous_validation_F1=winners.iloc[-1]['Val_F1'],
        Recreated_validation_F1=history.iloc[-1]['Val_F1'],Mode=expected_mode)]).to_csv(
        tables/'reused_search_provenance.csv',index=False)
    print('Reused 55-run search configuration; recreated validation-trained model.',flush=True)
    print('Previous validation F1:',winners.iloc[-1]['Val_F1'],
          'Recreated validation F1:',history.iloc[-1]['Val_F1'],flush=True)
    return cfg,weights,data


# ==================== 11. MAIN PROGRAM ====================
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA_FILE)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--skip-test',action='store_true',help='Save model without evaluating previously used holdout.')
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--reuse-search',type=Path,
        help='Previous completed Result_tables folder; reuse its validated best configuration instead of repeating 55 runs.')
    parser.add_argument('--smoke-test',action='store_true',help='Functional check: ~2000 rows, 2 epochs; not research results.')
    args=parser.parse_args()
    root=args.output or Path(__file__).resolve().parent/('BPNN_balanced_smoke' if args.smoke_test else 'BPNN_balanced_output')
    tables=root/'Result_tables'; plots=root/'Plot_images'
    if args.reuse_search and args.reuse_search.resolve()==tables.resolve():
        raise ValueError('Use a different output directory from the previous search.')
    tables.mkdir(parents=True,exist_ok=True); plots.mkdir(parents=True,exist_ok=True)
    write_plan(tables)  # Lecturer requirement: plan first, execute afterwards.
    print('Plan saved:',tables/'experimental_plan.csv',flush=True)
    if args.plan_only: return
    df,y=load_data(args.data)
    if args.smoke_test:
        print('SMOKE TEST ONLY: do not use these results in the report.',flush=True)
        ids,_=stratified_split(y,1-min(2000/len(y),1)); df=df.iloc[ids].reset_index(drop=True); y=y[ids]
    # Separate the final test data BEFORE fitting preprocessing or tuning.
    dev,test=stratified_split(y,TEST_SIZE)
    a,b=stratified_split(y[dev],VAL_SIZE); pool,val=dev[a],dev[b]
    assert not np.intersect1d(dev,test).size and not np.intersect1d(pool,val).size
    print(f'Dataset={df.shape}; development={len(dev)}; validation={len(val)}; test={len(test)}',flush=True)
    audit(df.iloc[dev],y[dev],tables,plots)
    plot_distribution_after(df.iloc[dev],tables,plots)  # Before vs after normalisation.
    gradient_check(prepare(df,y,pool,val),tables)
    if args.reuse_search:
        best,weights,selected_data=reuse_completed_search(args.reuse_search,df,y,pool,val,tables,args.smoke_test)
    else:
        best,weights,selected_data=tune(df,y,pool,val,tables,plots,args.smoke_test)
    thresholds=tune_threshold(selected_data,weights,best,tables,plots)
    # Freeze every decision rule BEFORE stability checks and holdout evaluation.
    pd.DataFrame([{**best,'threshold':thresholds['best_f1'],
                   'balanced_threshold':thresholds['balanced'],
                   'reference_threshold':thresholds['fixed_0_5']}]).to_csv(tables/'best_configuration.csv',index=False)
    verify_generalization(df,y,dev,pool,val,best,thresholds,tables,plots,args.smoke_test)
    final_evaluation(df,y,dev,test,best,thresholds,tables,plots,root,args.smoke_test,args.skip_test)
    print('Finished. Output folder:',root,flush=True)


if __name__=='__main__':
    main()
