"""BULLY-SHIELD AI | prototipe riset sintetis, berjalan lokal."""
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve
from core import FEATURES, DATA_PATH, validate, fit_experiment, explain_rf

st.set_page_config(page_title='BULLY-SHIELD AI', page_icon='🛡️', layout='wide')
st.markdown('''<style>
.block-container {padding-top:2rem; max-width:1250px;}
[data-testid="stMetric"] {background:#fff; padding:16px; border:1px solid #dce5ee; border-radius:12px;}
.hero {background:#173b56; color:white; padding:24px; border-radius:14px; margin-bottom:14px;}
.hero h1 {color:white; margin:0; font-size:2rem; padding:0;}
.hero p {color:#cce2e9; margin:6px 0 0;}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🛡️ BULLY-SHIELD AI</h1><p>Research Prototype · Explainable Machine Learning · Cloud V1.0</p></div>',unsafe_allow_html=True)
st.warning('MODE SIMULASI — hanya untuk data sintetis. Bukan alat skrining nyata, bukan diagnosis, dan tidak boleh dipakai untuk menilai mahasiswa.')

@st.cache_data(show_spinner=False)
def load_default(): return validate(pd.read_csv(DATA_PATH))

@st.cache_resource(show_spinner=False)
def train_cached(df):
    start=time.perf_counter(); result=fit_experiment(df); result['seconds']=time.perf_counter()-start
    return result

st.sidebar.title('Research workspace')
page=st.sidebar.radio('Menu',['Dashboard','Dataset & Preprocessing','Training & Evaluasi','Simulasi Prediksi','Explainable AI (SHAP)'])
st.sidebar.caption('Mode demo cloud • data dummy • TKT 3 (target penelitian, bukan capaian terbukti)')
# Demo cloud hanya memakai dataset sintetis bawaan. Tidak menerima unggahan publik.
df=load_default()

if page=='Dashboard':
    st.header('Ringkasan eksperimen')
    c=st.columns(4)
    c[0].metric('Responden dummy',len(df)); c[1].metric('Y = 0',int((df.Y==0).sum())); c[2].metric('Y = 1',int(df.Y.sum())); c[3].metric('Prediktor T1',len(FEATURES))
    left,right=st.columns([1,1])
    with left:
        st.subheader('Distribusi outcome T2')
        st.bar_chart(df.Y.value_counts().sort_index().rename(index={0:'Tidak melaporkan',1:'Melaporkan'}))
    with right:
        st.subheader('Rata-rata skor T1')
        st.bar_chart(df[list(FEATURES)].mean().rename(index=FEATURES))
    st.info('Mulai dari menu Dataset & Preprocessing, lanjut ke Training & Evaluasi, lalu Simulasi Prediksi dan Explainable AI.')
    st.caption('Y dibangkitkan secara probabilistik dari mekanisme simulasi; hubungan tersebut bukan bukti empiris.')

elif page=='Dataset & Preprocessing':
    st.header('Dataset & pemeriksaan kualitas')
    c=st.columns(3); c[0].metric('Baris valid',len(df)); c[1].metric('Nilai kosong',int(df.isna().sum().sum())); c[2].metric('ID duplikat',int(df.ID.duplicated().sum()))
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.download_button('Unduh CSV dataset aktif',df.to_csv(index=False).encode('utf-8'),'dataset_dummy.csv','text/csv')
    st.subheader('Kamus variabel')
    st.dataframe(pd.DataFrame({'Kolom':list(FEATURES)+['Y'],'Arti':list(FEATURES.values())+['Outcome perundungan T2 (simulasi)'],'Rentang':['1–5']*9+['0 atau 1']}),hide_index=True,use_container_width=True)
    st.caption('Skor T1 sintetis; 1 = tingkat rendah dan 5 = tingkat tinggi untuk masing-masing indikator. Bukan skor instrumen tervalidasi. ID tidak dilatih sebagai fitur.')
    st.info('Pemeriksaan dilakukan otomatis. Karena dataset bersih dan semua skor numerik, tidak dilakukan imputasi, normalisasi atau oversampling pada demo ini.')

else:
    try:
        with st.spinner('Melatih / memuat hasil model ...'):
            result=train_cached(df)
    except Exception as e:
        st.error(f'Pelatihan gagal: {e}'); st.stop()
    if page=='Training & Evaluasi':
        st.header('Training & Evaluasi Model')
        c=st.columns(4); c[0].metric('Data latih',len(result['xtrain'])); c[1].metric('Data uji',len(result['xtest'])); c[2].metric('Model pilihan CV',result['best']); c[3].metric('Waktu training',f"{result['seconds']:.2f} detik")
        st.caption('Split stratifikasi 75:25, seed 42. Model pilihan berdasarkan rata-rata ROC-AUC 5-fold CV pada data latih; tabel berikut juga memuat hasil holdout. Batas kelas demo 0,5.')
        st.dataframe(result['metrics'].round(3),use_container_width=True,hide_index=True)
        st.download_button('Unduh hasil evaluasi',result['metrics'].to_csv(index=False).encode(),'evaluasi_dummy.csv','text/csv')
        selected=st.selectbox('Pilih model untuk detail',list(result['models']),index=list(result['models']).index(result['best']))
        p=result['probs'][selected]; y=result['ytest']; cm=confusion_matrix(y,p>=.5,labels=[0,1])
        a,b=st.columns(2)
        with a:
            st.subheader('Confusion matrix')
            fig,ax=plt.subplots(figsize=(4,3)); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xlabel='Prediksi',ylabel='Aktual');
            for i in range(2):
                for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#182c43')
            st.pyplot(fig); plt.close(fig)
        with b:
            st.subheader('Kurva ROC')
            fpr,tpr,_=roc_curve(y,p); fig,ax=plt.subplots(figsize=(4,3)); ax.plot(fpr,tpr,label=selected); ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1.02)); ax.legend(fontsize=7); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.warning('Hasil evaluasi hanya menguji jalannya kode pada data buatan. Tidak mengukur kemampuan prediksi pada mahasiswa nyata.')
    elif page=='Simulasi Prediksi':
        st.header('Simulasi prediksi')
        st.caption('Pilih skor contoh. Model dilatih otomatis pada data dummy aktif. Random Forest digunakan agar penjelasan berikut konsisten dengan menu SHAP.')
        with st.form('demo_prediction'):
            values={}; cols=st.columns(3)
            for i,(code,label) in enumerate(FEATURES.items()):
                with cols[i%3]: values[code]=st.slider(f'{code} · {label}',1.0,5.0,3.0,.1)
            submitted=st.form_submit_button('Jalankan simulasi',type='primary')
        if submitted:
            row=pd.DataFrame([values],columns=list(FEATURES)); model=result['models']['Random Forest']; p=float(model.predict_proba(row)[0,1]); st.metric('Probabilitas keluaran model dummy (Y=1)',f'{p:.1%}')
            try:
                sv,base=explain_rf(model,row)
                st.caption(f'Nilai dasar SHAP {base:.3f}; kontribusi ditambah nilai dasar = {base+sv[0].sum():.3f}.')
                contributions=pd.Series(sv[0],index=list(FEATURES.values())).sort_values()
                fig,ax=plt.subplots(figsize=(8,4)); ax.barh(contributions.index,contributions.values,color=['#c26d54' if v>0 else '#19887c' for v in contributions]); ax.axvline(0,color='gray'); ax.set_xlabel('Kontribusi SHAP terhadap probabilitas Y=1'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            except Exception as e: st.error(f'Penjelasan SHAP gagal: {e}')
            st.info('Angka tersebut bukan risiko nyata. Kontribusi SHAP menjelaskan perilaku model sintetis, bukan sebab terjadinya perundungan.')
    else:
        st.header('Explainable AI — SHAP')
        st.caption('Tree SHAP pada Random Forest; penjelasan kelas Y=1 pada data uji yang tidak digunakan melatih model. RF dipilih untuk demonstrasi XAI, walaupun model pilihan CV dapat berbeda.')
        try:
            model=result['models']['Random Forest']; x=result['xtest']; vals,base=explain_rf(model,x)
            importance=pd.Series(np.abs(vals).mean(axis=0),index=list(FEATURES.values())).sort_values()
            fig,ax=plt.subplots(figsize=(8,4)); ax.barh(importance.index,importance.values,color='#257a8c'); ax.set_xlabel('Mean |SHAP| (probabilitas)'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.dataframe(importance.sort_values(ascending=False).rename('Mean |SHAP|').reset_index(names='Indikator'),hide_index=True,use_container_width=True)
            st.subheader('Penjelasan satu contoh data uji')
            idx=st.selectbox('ID dummy',x.index.tolist(),format_func=lambda i: str(df.loc[i,'ID']))
            pos=x.index.get_loc(idx); p=float(model.predict_proba(x.iloc[[pos]])[0,1]); st.metric('Keluaran model dummy',f'{p:.1%}'); st.caption(f'Nilai dasar {base:.3f}; nilai dasar + jumlah SHAP = {base+vals[pos].sum():.3f}.')
            c=pd.Series(vals[pos],index=list(FEATURES.values())).sort_values(); fig,ax=plt.subplots(figsize=(8,4)); ax.barh(c.index,c.values,color=['#c26d54' if v>0 else '#19887c' for v in c]); ax.axvline(0,color='gray'); ax.set_xlabel('Kontribusi SHAP terhadap probabilitas Y=1'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption('Positif menaikkan keluaran, negatif menurunkan keluaran relatif terhadap nilai dasar. Bukan bukti kausal.')
        except Exception as e: st.error(f'Penjelasan SHAP gagal: {e}')
