"""Streamlit portfolio dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, precision_recall_curve, confusion_matrix,
                             precision_score, recall_score, balanced_accuracy_score)
from sklearn.calibration import calibration_curve
from analysis import cls_metrics

ROOT=Path(__file__).resolve().parent
A=ROOT/'artifacts'
st.set_page_config(page_title='Applied ML Lab | John Bernard Conteh',page_icon='📊',layout='wide')
st.markdown("""<style>
.block-container {max-width: 1220px; padding-top: 2rem;}
[data-testid="stMetric"] {background-color: rgba(125,145,165,.08); border:1px solid rgba(125,145,165,.25); border-radius:12px; padding:16px;}
</style>""",unsafe_allow_html=True)

@st.cache_data
def read_json(name): return json.loads((A/name).read_text())
@st.cache_data
def read_csv(name): return pd.read_csv(A/name)
@st.cache_resource
def read_model(name): return joblib.load(A/name)

def table(rows,drop=None):
    d=pd.DataFrame(rows)
    if drop: d=d.drop(columns=drop,errors='ignore')
    st.dataframe(d.round(3),hide_index=True,width="stretch")
def chart(fig):
    st.pyplot(fig,clear_figure=True);plt.close(fig)
def setup_plot():
    fig,ax=plt.subplots(figsize=(6.5,3.8),layout='constrained')
    ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.15)
    return fig,ax
def audit(meta):
    with st.expander('Data quality and evaluation protocol'):
        a=meta['audit']; st.json({k:v for k,v in a.items() if k!='missing'})
        st.write('Original missing values', {k:v for k,v in a['missing'].items() if v} or 'None')

st.sidebar.title('Applied ML Lab')
page=st.sidebar.radio('Case study',['Overview','01 · House price regression','02 · Country clustering','03 · NBA career classification'])
st.sidebar.caption('John Bernard Conteh')
required=['regression.json','clustering.json','classification.json','regression.joblib','classification.joblib']
if not all((A/x).exists() for x in required):
    st.error('Experiment artifacts are missing. Place the supplied datasets in data/ and run python analysis.py before starting the dashboard.')
    st.stop()
reg,clu,cls=[read_json(x+'.json') for x in ['regression','clustering','classification']]
if page=='Overview':
    st.title('Applied machine learning')
    st.write('Three reproducible case studies in prediction, segmentation and decision support.')
    a,b,c=st.columns(3)
    for col,label,metric,detail in [(a,'Property valuation',reg['selected'],'Selected by lowest 5-fold development MAE'),(b,'Country segmentation',clu['selected'],'Selected by silhouette with minimum cluster size'),(c,'Rookie career longevity',cls['selected'],'Selected by highest 5-fold development ROC AUC')]:
        with col:
            st.subheader(label);st.metric('Selected model',metric);st.caption(detail)
    st.subheader('How the experiments are evaluated')
    st.write('Prediction models use separate holdout sets and development cross-validation. Clustering is assessed with internal separation scores, resampling stability and sensitivity to feature choices. All results are research demonstrations on supplied coursework data, not current market valuations, funding decisions or player selection systems.')
    st.caption('See the README and technical report for reproducibility and limitations.')
elif page.startswith('01'):
    st.title('House price regression');st.caption('King County, USA · Sale price in USD')
    m=next(r for r in reg['models'] if r['model']==reg['selected'])
    a,b,c=st.columns(3); a.metric('Holdout MAE',f"${m['MAE']:,.0f}");b.metric('Holdout R²',f"{m['R2']:.3f}");c.metric('90% target interval: observed coverage',f"{reg['test_coverage']:.1%}")
    st.write(f"Selected using development MAE: **{reg['selected']}**. R² measures explained variance, not percentage accuracy.")
    tab1,tab2,tab3=st.tabs(['Model comparison','Error analysis','Estimate a price'])
    with tab1:
        table(reg['models'],['parameters'])
        st.bar_chart(pd.DataFrame(reg['models']).set_index('model')[['CV MAE','MAE']])
        st.caption('Lower MAE is better. Holdout scores are descriptive; model selection used cross-validation only.')
    with tab2:
        d=read_csv('regression_predictions.csv'); a,b=st.columns(2)
        with a:
            fig,ax=setup_plot(); ax.scatter(d.actual,d.prediction,s=10,alpha=.35,color='#197b91'); bounds=[0,max(d.actual.max(),d.prediction.max())];ax.plot(bounds,bounds,'--',color='gray');ax.set(xlabel='Actual price (USD)',ylabel='Predicted price (USD)',title='Holdout predictions (sample)');chart(fig)
        with b:
            fig,ax=setup_plot();ax.scatter(d.prediction,d.error,s=10,alpha=.35,color='#197b91');ax.axhline(0,color='gray',ls='--');ax.set(xlabel='Predicted price (USD)',ylabel='Prediction minus actual (USD)',title='Residuals (sample)');chart(fig)
        st.subheader('Error by actual price quartile');table(reg['bands'])
        st.subheader('Permutation importance');table(reg['importance'][:10]);st.caption('Increase in test MAE after shuffling. These are associations; correlated features may share importance.')
    with tab3:
        st.info('Illustrative historical model only. The interval uses a separate calibration set; coverage is marginal, not guaranteed for an individual home.')
        with st.form('house'):
            vals={}; columns=st.columns(3)
            skip={'zipcode','sqft_above'}
            for i,(name,default) in enumerate(reg['defaults'].items()):
                if name in skip: continue
                lo,hi=reg['ranges'][name]
                with columns[i%3]:
                    vals[name]=st.number_input(name.replace('_',' ').title(),min_value=float(lo),max_value=float(hi),value=float(default),key='h'+name,format='%.3f' if name in ('lat','long') else '%.2f')
            vals['zipcode']=st.selectbox('ZIP code',reg['zipcodes'])
            submitted=st.form_submit_button('Estimate house price',type='primary')
        if submitted:
            vals['sqft_above']=vals['sqft_living']-vals['sqft_basement']
            if vals['sqft_above']<0 or (vals['yr_renovated']!=0 and vals['yr_renovated']<vals['yr_built']):
                st.error('Check basement area and renovation year.')
            else:
                p=float(read_model('regression.joblib').predict(pd.DataFrame([vals]))[0]);q=reg['interval_half_width']
                st.metric('Estimated sale price',f'${p:,.0f}');st.write(f'Historical 90% target prediction interval: ${max(0,p-q):,.0f} to ${p+q:,.0f}.')
                st.caption('Inputs within individual training ranges may still form an unusual combination; verify the ZIP and coordinates agree.')
    audit(reg)
elif page.startswith('02'):
    st.title('Country socioeconomic clustering');st.caption('167 countries · Nine indicators from the supplied snapshot')
    selected=next(r for r in clu['models'] if r['model']==clu['selected'])
    a,b,c=st.columns(3);a.metric('Selected groups',selected['k']);b.metric('Silhouette',f"{selected['silhouette']:.3f}");c.metric('Subset stability ARI',f"{selected['stability ARI']:.3f}")
    st.write(f"Selected: **{clu['selected']}**. Group labels are ordered by decreasing median child mortality, not by overall national worth.")
    d=read_csv('country_clusters.csv')
    a,b=st.columns([1.25,1])
    with a:
        fig,ax=setup_plot()
        for label,g in d.groupby('group'): ax.scatter(g.PC1,g.PC2,label=label,s=30,alpha=.75)
        ax.legend();v=clu['PCA explained variance'];ax.set(xlabel=f'PC1 ({v[0]:.1%})',ylabel=f'PC2 ({v[1]:.1%})',title='PCA projection of all nine indicators');chart(fig)
    with b:
        country=st.selectbox('Explore a country',sorted(d.country),index=sorted(d.country).index('Sierra Leone') if 'Sierra Leone' in set(d.country) else 0)
        row=d[d.country==country].iloc[0]; st.metric(country,row['group']); st.dataframe(row.drop(['country','group','PC1','PC2']).rename('Indicator value'),width="stretch")
    st.subheader('Median group profiles');table(clu['profiles'])
    st.caption('Profiles describe the dataset snapshot. Cluster membership is not an aid eligibility rule.')
    st.subheader('Model selection and feature sensitivity');table(clu['models']);table(clu['sensitivity'])
    st.write('Silhouette: higher is better. Davies–Bouldin: lower is better. ARI near 1 indicates similar assignments; near 0 indicates chance-level agreement. The PCA view is for illustration; clustering was performed in the full transformed space.')
    audit(clu)
else:
    st.title('NBA rookie career classification');st.caption('Positive class: career length of at least five years, as recorded in the dataset')
    m=next(r for r in cls['models'] if r['model']==cls['selected'])
    a,b,c=st.columns(3);a.metric('Holdout ROC AUC',f"{m['ROC AUC']:.3f}");b.metric('Average precision',f"{m['AP']:.3f}");c.metric('Brier score',f"{m['Brier']:.3f}")
    st.write(f"Selected: **{cls['selected']}**, by development ROC AUC. Test bootstrap AUC interval: {cls['auc_ci'][0]:.3f}–{cls['auc_ci'][1]:.3f}.")
    tabs=st.tabs(['Model comparison','Threshold explorer','Feature analysis','Estimate longevity'])
    d=read_csv('classification_predictions.csv'); y=d.actual
    with tabs[0]:
        table(cls['models'],['parameters']);st.subheader('Feature-set experiments (development CV)');table(cls['cv_features'],['parameters'])
        a,b=st.columns(2)
        with a:
            fig,ax=setup_plot()
            for name in d.columns[1:]:
                fpr,tpr,_=roc_curve(y,d[name]);ax.plot(fpr,tpr,label=name)
            ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves');ax.legend(fontsize=7);chart(fig)
        with b:
            fig,ax=setup_plot()
            for name in d.columns[1:]:
                pr,re,_=precision_recall_curve(y,d[name]);ax.plot(re,pr,label=name)
            ax.axhline(y.mean(),ls='--',color='gray');ax.set(xlabel='Recall',ylabel='Precision',title='Precision–recall curves');ax.legend(fontsize=7);chart(fig)
        fig,ax=setup_plot();frac,mean=calibration_curve(y,d[cls['selected']],n_bins=8,strategy='quantile');ax.plot(mean,frac,'o-',label=cls['selected']);ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='Mean predicted probability',ylabel='Observed positive fraction',title='Holdout reliability diagram');ax.legend();chart(fig)
    with tabs[1]:
        st.info('The default is the development-selected threshold. Exploring the test set is descriptive only; do not retune and claim an independent evaluation.')
        t=st.slider('Decision threshold',0.0,1.0,float(round(cls['threshold'],2)),.01)
        metrics=cls_metrics(y,d[cls['selected']],t)
        a,b,c=st.columns(3);a.metric('Precision',f"{metrics['precision']:.1%}");b.metric('Recall',f"{metrics['recall']:.1%}");c.metric('Balanced accuracy',f"{metrics['balanced accuracy']:.1%}")
        cm=confusion_matrix(y,d[cls['selected']]>=t,labels=[0,1]);st.dataframe(pd.DataFrame(cm,index=['Actual <5','Actual ≥5'],columns=['Predicted <5','Predicted ≥5']),width="stretch")
    with tabs[2]:
        st.subheader('Permutation importance');table(cls['importance'][:12])
        st.subheader('Spearman correlations with target');st.bar_chart(pd.Series(cls['correlation'],name='Spearman rho'))
        st.caption('Correlation and importance are descriptive, not causal. Related playing statistics can obscure individual importance.')
    with tabs[3]:
        st.info('Demonstration only. No career guarantees; scouting decisions need broader context and human review.')
        selected=next(r for r in cls['models'] if r['model']==cls['selected'])
        model=read_model('classification.joblib')
        features=model.named_steps['pre'].transformers_[0][2]
        with st.form('player'):
            vals=cls['defaults'].copy();columns=st.columns(3)
            for i,name in enumerate(features):
                lo,hi=cls['ranges'][name]
                with columns[i%3]:
                    vals[name]=st.number_input(name,min_value=float(lo),max_value=float(hi),value=float(vals[name]),key='p'+name)
            submitted=st.form_submit_button('Estimate recorded outcome probability',type='primary')
        if submitted:
            p=float(model.predict_proba(pd.DataFrame([vals]))[0,1])
            st.metric('Estimated probability of ≥5 years',f'{p:.1%}')
            st.write('Above development threshold' if p>=cls['threshold'] else 'Below development threshold')
            st.caption('Probabilities have not been recalibrated. Inputs may be individually valid yet implausible together.')
    audit(cls)

st.sidebar.divider()

st.sidebar.link_button(
    "View Source Code on GitHub",
    "https://github.com/JohnBernardConteh/applied-machine-learning-lab",
    icon=":material/code:",
    use_container_width=True
)