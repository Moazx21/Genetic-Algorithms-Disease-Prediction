import ast
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split, StratifiedKFold
from project import (BASE, load_data, model, make_fitness, evaluate, run,
                     ga_scratch, ga_library, save_results, GENERATIONS)

st.set_page_config(page_title='GenMed AI | Research Studio', page_icon='🧬', layout='wide')
st.markdown('''<style>
.block-container{max-width:1450px;padding-top:2.2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#10253C;color:#fff}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span{color:#E5EFF9}
[data-testid="stSidebar"] [role="radiogroup"]{gap:9px}
[data-testid="stMetric"]{background:white;border:1px solid #DFE7EF;border-radius:14px;padding:20px;box-shadow:0 3px 12px #10253C08}
[data-testid="stMetricValue"]{font-size:2rem;color:#123651}
.hero{background:linear-gradient(115deg,#10253C,#12576A);padding:34px;border-radius:18px;color:white;margin-bottom:24px}
.hero h1{color:white;margin:4px 0;font-size:2.1rem}.hero p{color:#D5EBF3;margin-bottom:0}
.eyebrow{font-size:11px;letter-spacing:2px;font-weight:700;color:#51D8CC}
.stButton button{border-radius:9px;font-weight:600;min-height:42px}
[data-testid="stToolbar"]{visibility:hidden}
</style>''', unsafe_allow_html=True)

@st.cache_data
def dataset():
    return load_data()

data, y = dataset()
names = data.columns.to_numpy()
X_train, X_test, y_train, y_test = train_test_split(data.to_numpy(), y, test_size=.2, random_state=42, stratify=y)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_train, y_train))

if 'rows' not in st.session_state:
    st.session_state.rows = {}
    st.session_state.histories = {}
    for folder in ['results', 'results_partial']:
        path = BASE / folder / 'comparison.csv'
        if path.exists():
            saved = pd.read_csv(path)
            for row in saved.to_dict('records'):
                row['confusion_matrix'] = ast.literal_eval(row['confusion_matrix'])
                st.session_state.rows[row['method']] = row
            hist = BASE / folder / 'fitness_history.csv'
            if hist.exists():
                h = pd.read_csv(hist).drop(columns=['generation'], errors='ignore')
                st.session_state.histories = {c: h[c].dropna().tolist() for c in h}
            st.session_state.source = 'Saved experiment · ' + folder
            break
    else:
        st.session_state.source = 'No experiments yet'

with st.sidebar:
    st.markdown('## 🧬 GenMed AI')
    st.caption('RESEARCH STUDIO / V2.0')
    page = st.radio('WORKSPACE', ['Overview','Dataset Explorer','Baseline Model','Genetic Optimization','Performance Comparison','Prediction Lab','About Project'], label_visibility='collapsed')
    st.divider()
    st.caption('EXPERIMENT SETTINGS')
    with st.expander('Advanced settings'):
        seed = int(st.number_input('Random seed', 0, 999999, 42))
        st.caption('Controls GA randomness. The train/test split stays fixed at 42.')
    st.caption('Educational research only')

rows = st.session_state.rows

def header(label, title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{label}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def chart(fig):
    fig.update_layout(template='plotly_white', paper_bgcolor='white', plot_bgcolor='white', margin=dict(l=25,r=25,t=40,b=25), font=dict(color='#172B45'), colorway=['#087F8C','#4666A8','#E6A04B','#8799AD','#5DAB8D'])
    st.plotly_chart(fig, use_container_width=True)

def metrics(row):
    cols = st.columns(4)
    for col, label, value in zip(cols,['Accuracy','Malignant recall','F1 score','Features selected'],[f"{row['accuracy']:.2%}",f"{row['recall']:.2%}",f"{row['f1']:.3f}",f"{row['features']} / {len(names)}"]):
        col.metric(label,value)

def matrix(row):
    fig = go.Figure(go.Heatmap(z=row['confusion_matrix'], x=['Benign','Malignant'], y=['Benign','Malignant'], text=row['confusion_matrix'], texttemplate='%{text}', colorscale='Teal', showscale=False))
    fig.update_layout(title='Confusion matrix',xaxis_title='Predicted',yaxis_title='Actual',height=330)
    fig.update_yaxes(autorange='reversed')
    chart(fig)

def mask_for(row):
    return np.isin(names, row['selected_features'].split('; '))

def chromosome(mask):
    cells = ''.join(f'<span title="{name}" style="display:inline-block;background:{"#087F8C" if bit else "#DFE7EF"};color:{"white" if bit else "#52667A"};border-radius:5px;padding:7px 9px;margin:3px;font-family:monospace">{int(bit)}</span>' for name,bit in zip(names,mask))
    st.markdown(cells,unsafe_allow_html=True)
    st.caption('Teal = selected · Gray = excluded · Hover for feature name')

def run_one(name, algorithm=None):
    fitness = make_fitness(X_train,y_train,folds)
    start = perf_counter()
    if algorithm:
        bar = st.progress(0,text='Initializing population')
        live = st.empty()
        def progress(g,v,m):
            bar.progress(min(g/GENERATIONS,1.0),text=f'Generation {g}/{GENERATIONS} · Best fitness {v:.4f} · {int(np.sum(m))} features')
            live.caption(f'Current chromosome: {" ".join(map(str,np.asarray(m,dtype=int)))}')
        mask, history = algorithm(fitness,len(names),seed,progress)
        st.session_state.histories[name] = history
        bar.progress(1.0,text='Optimization complete')
    else:
        mask = np.ones(len(names),dtype=bool)
    elapsed = perf_counter()-start if algorithm else 0
    rows[name] = evaluate(name,mask,X_train,X_test,y_train,y_test,elapsed,fitness,names)
    st.session_state.source = 'Session results · individual runs may use different seeds'

if page == 'Overview':
    header('01 / WORKSPACE','Intelligent feature optimization','Breast tumor classification · Genetic algorithms · Comparative machine learning')
    for col,label,value in zip(st.columns(4),['Dataset samples','Input features','Target classes','Completed methods'],[len(data),len(names),2,f'{len(rows)} / 5']): col.metric(label,value)
    st.subheader('Experiment workflow')
    for col,title,desc in zip(st.columns(3),['01  Explore','02  Optimize','03  Compare'],['Inspect numerical measurements and class distribution.','Search binary feature subsets using custom GA and PyGAD.','Evaluate accuracy, feature reduction and runtime on a held-out test set.']):
        with col: st.markdown(f'**{title}**'); st.write(desc)
    if rows:
        best=max(rows.values(),key=lambda r:r['accuracy'])
        st.subheader('Best observed test accuracy'); metrics(best); st.caption(best['method']+' · '+st.session_state.source)
    st.info('Use the workspace menu to run individual experiments or the complete benchmark.')
elif page == 'Dataset Explorer':
    header('02 / DATA','Dataset explorer','Wisconsin Diagnostic Breast Cancer · Numerical cell measurements')
    a,b=st.columns(2)
    with a: chart(px.pie(names=['Benign','Malignant'],values=[int((y==0).sum()),int(y.sum())],hole=.65,title='Class distribution'))
    with b:
        feature=st.selectbox('Inspect feature',names)
        chart(px.histogram(data.assign(Class=np.where(y==1,'Malignant','Benign')),x=feature,color='Class',barmode='overlay',opacity=.65,title='Measurement distribution'))
    t1,t2,t3=st.tabs(['Data preview','Summary statistics','Correlation matrix'])
    with t1: st.dataframe(data.assign(diagnosis=np.where(y==1,'Malignant','Benign')),use_container_width=True)
    with t2: st.dataframe(data.describe().T,use_container_width=True)
    with t3: chart(go.Figure(go.Heatmap(z=data.corr(),x=names,y=names,zmin=-1,zmax=1,colorscale='RdBu',reversescale=True)).update_layout(height=780))
elif page == 'Baseline Model':
    header('03 / BASELINE','Traditional machine learning','Logistic regression using all 30 features · Standardized inputs')
    if st.button('Train baseline model',type='primary'):
        with st.spinner('Training and evaluating model'): run_one('All features')
    if 'All features' in rows:
        row=rows['All features']; metrics(row); matrix(row)
        st.caption(f"Training: {row['training_seconds']:.4f} s · Prediction per test batch: {row['prediction_ms']:.4f} ms")
elif page == 'Genetic Optimization':
    header('04 / OPTIMIZATION','Genetic algorithm laboratory','Binary encoding · Tournament selection · Single-point crossover · Bit-flip mutation · Elitism')
    st.caption('Population 30 · Generations 50 · Crossover 80% · Mutation 5% per gene · Elites 2')
    name=st.radio('Implementation',['GA from scratch','GA with PyGAD'],horizontal=True)
    if st.button('Start optimization',type='primary'):
        try: run_one(name,ga_scratch if name=='GA from scratch' else ga_library)
        except ImportError: st.error('Install PyGAD with python -m pip install pygad, then retry.')
        except Exception as exc: st.error(f'Experiment failed: {exc}')
    if name in rows:
        row=rows[name]; metrics(row); st.metric('Fitness',f"{row['fitness']:.4f}")
        chromosome(mask_for(row)); st.dataframe(pd.DataFrame({'Selected feature':row['selected_features'].split('; ')}),hide_index=True,use_container_width=True)
        if name in st.session_state.histories: chart(px.line(y=st.session_state.histories[name],labels={'x':'Generation','y':'Best fitness'},title='Convergence history'))
        matrix(row)
elif page == 'Performance Comparison':
    header('05 / BENCHMARK','Performance comparison','Compare five methods with the same classifier and held-out test split')
    if st.button('Run complete benchmark',type='primary'):
        bar=st.progress(0,text='Preparing benchmark')
        def progress(name,g,v,m):
            offset=0 if name=='GA from scratch' else .5
            bar.progress(min(offset+.5*g/GENERATIONS,1.),text=f'{name} · Generation {g}/{GENERATIONS} · Fitness {v:.4f}')
        try:
            result,hist=run(seed,progress=progress)
            save_results(result,hist,BASE/'results')
            rows.clear(); rows.update({r['method']:r for r in result.to_dict('records')})
            st.session_state.histories=hist; st.session_state.source=f'Complete benchmark · seed {seed}'
            bar.progress(1.,text='Benchmark complete')
        except Exception as exc: st.error(f'Benchmark failed: {exc}')
    st.caption(st.session_state.source)
    if rows:
        frame=pd.DataFrame(rows.values())
        if len(frame)<5: st.warning('Partial results: run the complete benchmark to include all five methods.')
        cols=['method','accuracy','precision','recall','f1','features','reduction_pct','fitness','selection_seconds','training_seconds','prediction_ms']
        st.dataframe(frame[cols].round(5),hide_index=True,use_container_width=True)
        a,b=st.columns(2)
        with a: chart(px.bar(frame,x='method',y='accuracy',color='method',title='Test accuracy').update_layout(showlegend=False,yaxis_tickformat='.0%'))
        with b: chart(px.bar(frame,x='method',y='features',color='method',title='Selected features').update_layout(showlegend=False))
        a,b=st.columns(2)
        with a: chart(px.bar(frame,x='method',y='selection_seconds',color='method',title='Feature search time (s)').update_layout(showlegend=False))
        with b: chart(px.bar(frame,x='method',y='recall',color='method',title='Malignant recall').update_layout(showlegend=False,yaxis_tickformat='.0%'))
        if st.session_state.histories:
            hist=pd.DataFrame({k:pd.Series(v) for k,v in st.session_state.histories.items()}); chart(px.line(hist,title='GA convergence',labels={'index':'Generation','value':'Best fitness','variable':'Method'}))
        st.download_button('Export comparison CSV',frame.to_csv(index=False),'comparison.csv','text/csv')
elif page == 'Prediction Lab':
    header('06 / DEMO','Prediction laboratory','Compare baseline and optimized classifiers on a held-out sample')
    st.warning('Educational demonstration only. Not a clinical diagnostic tool.')
    options=[k for k in rows if k.startswith('GA')]
    if not options: st.info('Run a genetic optimization experiment first.')
    else:
        name=st.selectbox('Optimized model',options)
        i=st.number_input('Held-out sample index',0,len(X_test)-1,0)
        mode=st.radio('Input source',['Held-out sample','Manual numerical measurements'],horizontal=True)
        sample=X_test[i].copy()
        if mode.startswith('Manual'):
            with st.expander('Edit measurements',expanded=True):
                cols=st.columns(3)
                for j,n in enumerate(names): sample[j]=cols[j%3].number_input(n,value=float(sample[j]),format='%.6f',key=f'input_{j}_{i}')
        if st.button('Compare predictions',type='primary'):
            for col,label,mask in zip(st.columns(2),['Baseline',name],[np.ones(len(names),bool),mask_for(rows[name])]):
                clf=model().fit(X_train[:,mask],y_train); probability=clf.predict_proba(sample[None,mask])[0,1]
                with col:
                    st.subheader(label); st.metric('Predicted class','Malignant' if probability>=.5 else 'Benign'); st.metric('Model probability (malignant)',f'{probability:.1%}'); st.caption(f'{mask.sum()} input features')
            if mode=='Held-out sample': st.info('Recorded class: '+('Malignant' if y_test[i] else 'Benign'))
else:
    header('07 / DOCUMENTATION','About GenMed AI','AI Lab · Soft Computing · Academic research prototype')
    st.markdown('''**Objective:** find a compact subset of features while maintaining classification performance.

**Fitness:** 0.95 × training cross-validation accuracy + 0.05 × (1 − selected fraction).

**Evaluation:** stratified 80/20 split; five-fold cross-validation only on training data. Malignant is the positive class. SelectKBest and RFE use the scratch GA feature count in the complete benchmark.

**Stack:** Python, NumPy, pandas, scikit-learn, PyGAD, Plotly, Matplotlib and Streamlit.

Search time, training time and prediction time are measured separately. GA does not guarantee the global optimum or a faster final classifier.''')
