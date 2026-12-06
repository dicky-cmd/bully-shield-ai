"""Logika eksperimen demo. Tidak untuk penilaian mahasiswa nyata."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, roc_curve

FEATURES = {
    'X1': 'Dukungan sosial', 'X2': 'Keterhubungan sosial', 'X3': 'Persepsi keamanan',
    'X4': 'Tekanan senioritas', 'X5': 'Resiliensi', 'X6': 'Iklim akademik positif',
    'X7': 'Interaksi digital negatif', 'X8': 'Riwayat perundungan', 'X9': 'Dukungan institusi'
}
TARGET = 'Y'
DATA_PATH = Path(__file__).resolve().parent / 'dataset_dummy_400.csv'

def generate_dummy(n=400, seed=42):
    rng = np.random.default_rng(seed)
    # Skor agregat T1 fiktif, bukan respons instrumen psikologi tervalidasi.
    social = rng.normal(0, 1, n)
    environment = rng.normal(0, 1, n)
    means = [3.5,3.4,3.5,2.5,3.4,3.5,2.5,2.2,3.2]
    effects = [social*.55,social*.60,environment*.55,-environment*.65,social*.35,environment*.60,-environment*.35,-environment*.35,environment*.40]
    x = np.column_stack([np.clip(np.round(m+e+rng.normal(0,.85,n),1),1,5) for m,e in zip(means,effects)])
    # Mekanisme pembangkitan Y T2 stokastik; bukan ambang skor atau data nyata.
    weights = np.array([-.50,-.30,-.50,.70,-.15,-.25,.40,.65,-.20])
    z = -1.05 + (x-3)@weights + .25*(x[:,3]-3)*(x[:,7]-3) + rng.normal(0,.50,n)
    p = 1/(1+np.exp(-z))
    y = rng.binomial(1,p)
    df = pd.DataFrame(x,columns=FEATURES.keys())
    df.insert(0,'ID',[f'DUMMY-{i:04d}' for i in range(1,n+1)])
    df['Y'] = y
    return df

def validate(df):
    required = ['ID',*FEATURES,TARGET]
    if not set(required).issubset(df.columns):
        raise ValueError('Kolom wajib: '+', '.join(required))
    df = df[required].copy()
    if df.isna().any().any(): raise ValueError('Ada nilai kosong. Gunakan dataset dummy lengkap.')
    if not df.ID.astype(str).str.fullmatch(r'DUMMY-\d+').all() or df.ID.duplicated().any():
        raise ValueError('ID harus unik dan berbentuk DUMMY-0001. Demo ini bukan untuk data asli.')
    for c in [*FEATURES,TARGET]: df[c]=pd.to_numeric(df[c],errors='raise')
    if not np.isfinite(df[list(FEATURES)].to_numpy()).all() or not df[list(FEATURES)].apply(lambda c:c.between(1,5).all()).all():
        raise ValueError('Skor X1–X9 harus berada pada 1–5.')
    if set(df.Y.unique()) != {0,1}: raise ValueError('Y wajib memiliki kedua kelas 0 dan 1.')
    if df.Y.value_counts().min()<15: raise ValueError('Setiap kelas memerlukan minimal 15 baris untuk demo.')
    df.Y=df.Y.astype(int)
    return df

def fit_experiment(df):
    df=validate(df)
    X=df[list(FEATURES)]; y=df.Y
    xtrain,xtest,ytrain,ytest=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    models={
        'Logistic Regression': LogisticRegression(max_iter=1000,random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150,max_depth=5,min_samples_leaf=5,random_state=42,n_jobs=1),
    }
    from xgboost import XGBClassifier
    models['XGBoost']=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,subsample=.85,colsample_bytree=.9,random_state=42,n_jobs=1,eval_metric='logloss')
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    scores={name:float(cross_val_score(model,xtrain,ytrain,cv=cv,scoring='roc_auc').mean()) for name,model in models.items()}
    # Pemilihan menggunakan CV train saja, tidak berdasarkan holdout.
    best=max(scores,key=scores.get)
    rows=[]; probs={}
    for name, model in models.items():
        model.fit(xtrain,ytrain)
        p=model.predict_proba(xtest)[:,1]; pred=(p>=.5).astype(int); probs[name]=p
        rows.append({'Model':name,'CV AUC (train)':scores[name],'ROC-AUC':roc_auc_score(ytest,p),'PR-AUC (AP)':average_precision_score(ytest,p),'Accuracy':accuracy_score(ytest,pred),'Precision':precision_score(ytest,pred,zero_division=0),'Recall':recall_score(ytest,pred,zero_division=0),'F1':f1_score(ytest,pred,zero_division=0),'Brier':brier_score_loss(ytest,p)})
    return {'models':models,'best':best,'metrics':pd.DataFrame(rows),'xtrain':xtrain,'xtest':xtest,'ytest':ytest,'probs':probs}

def explain_rf(model, data):
    import shap
    exp=shap.TreeExplainer(model)
    sv=exp.shap_values(data)
    if isinstance(sv,list): vals=np.asarray(sv[1])
    else:
        vals=np.asarray(sv)
        if vals.ndim==3: vals=vals[:,:,1]
    base=float(np.asarray(exp.expected_value).reshape(-1)[-1])
    if vals.shape != data.shape: raise ValueError('Bentuk keluaran SHAP tidak sesuai.')
    return vals,base

if __name__=='__main__':
    DATA_PATH.parent.mkdir(exist_ok=True)
    generate_dummy().to_csv(DATA_PATH,index=False)
