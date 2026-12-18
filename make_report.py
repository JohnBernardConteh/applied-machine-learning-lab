"""Generate the six-page portfolio report with reproducible charts."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader
import io

ROOT=Path(__file__).resolve().parent; A=ROOT/'artifacts'
r,c,n=[json.loads((A/(x+'.json')).read_text()) for x in ['regression','clustering','classification']]
W,H=A4; margin=42; width=W-2*margin
navy=HexColor('#183348');teal=HexColor('#147d92');gray=HexColor('#526574');light=HexColor('#eaf2f5')
pdf=canvas.Canvas(str(ROOT/'TECHNICAL_REPORT.pdf'),pagesize=A4)
pdf.setTitle('Applied ML Lab | Technical report');pdf.setAuthor('John Bernard Conteh')
style=ParagraphStyle('body',fontName='Helvetica',fontSize=10.5,leading=14.6,textColor=navy,spaceAfter=0)
small=ParagraphStyle('small',parent=style,fontSize=9.1,leading=12)
page=0
def start(task,title,subtitle):
 global page,y
 page+=1;pdf.setFillColor(navy);pdf.rect(0,H-100,W,100,fill=1,stroke=0)
 pdf.setFillColor(HexColor('#b6e6eb'));pdf.setFont('Helvetica-Bold',11);pdf.drawString(margin,H-30,task.upper())
 pdf.setFillColor(white);pdf.setFont('Helvetica-Bold',22);pdf.drawString(margin,H-59,title)
 pdf.setFont('Helvetica',10);pdf.drawString(margin,H-80,subtitle)
 y=H-124
def para(s,sty=style,gap=10):
 global y
 p=Paragraph(s,sty);_,h=p.wrap(width,1000);p.drawOn(pdf,margin,y-h);y-=h+gap
def heading(s):
 global y
 pdf.setFillColor(teal);pdf.setFont('Helvetica-Bold',13);pdf.drawString(margin,y-13,s);y-=22
def tbl(headers,rows,widths=None):
 global y
 t=Table([headers]+rows,colWidths=widths or [width/len(headers)]*len(headers),repeatRows=1)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),9),('ALIGN',(1,0),(-1,-1),'RIGHT'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[light,white]),('TEXTCOLOR',(0,1),(-1,-1),navy)]))
 _,h=t.wrap(width,999);t.drawOn(pdf,margin,y-h);y-=h+12
def figplot(fig,h=190):
 global y
 buf=io.BytesIO();fig.savefig(buf,format='png',dpi=150,bbox_inches='tight');buf.seek(0);plt.close(fig)
 pdf.drawImage(ImageReader(buf),margin,y-h,width=width,height=h,preserveAspectRatio=True,anchor='c',mask='auto');y-=h+8
def end():
 if y<43: raise RuntimeError(f'Page {page} overflow: {y}')
 pdf.setStrokeColor(light);pdf.line(margin,35,W-margin,35);pdf.setFillColor(gray);pdf.setFont('Helvetica',8.5)
 pdf.drawString(margin,22,'John Bernard Conteh  |  Applied ML Lab  |  Portfolio revision')
 pdf.drawRightString(W-margin,22,f'{page} / 6');pdf.showPage()
def axes():
 fig,ax=plt.subplots(figsize=(7.6,3.0),layout='constrained');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);return fig,ax

start('Task 1 / Regression','Predicting house sale prices','King County, USA  •  Construction and comparative evaluation')
para('<b>Client question.</b> Can a model predict sale prices from property characteristics more accurately than a simple size-based estimate, and where should a client distrust it?')
heading('Data and experimental design')
para('The supplied dataset contains 21,613 sales and 18 predictors. Five identical rows were removed; no values were missing. Identical predictor rows were grouped to reduce overlap across splits: 12,955 training, 4,330 interval calibration and 4,323 final test records. Five-fold grouped cross-validation (CV) on training data determined model and hyperparameters using mean absolute error (MAE).')
para('The median predictor is a no-information benchmark. Ordinary least squares minimizes squared errors: living area alone, area plus grade, then 17 predictors. ZIP is one-hot encoded rather than treated as a continuous number, and sqft_above is omitted because living area includes basement area. Ridge adds an L2 penalty. Histogram gradient boosting fits sequential trees to residual gradients, capturing nonlinear relationships and interactions. All learned preprocessing is inside pipelines (analysis.py).')
heading('Comparable model results')
tbl(['Model','CV MAE ($)','Test MAE ($)','Test RMSE ($)','Test R²'],[[x['model'],f"{x['CV MAE']:,.0f}",f"{x['MAE']:,.0f}",f"{x['RMSE']:,.0f}",f"{x['R2']:.3f}"] for x in r['models']],[146,91,91,96,89])
para('Extended linear regression improves considerably over size alone. Ridge does not meaningfully improve the linear model, suggesting the tested penalty is not a major solution. Gradient boosting (31 leaves, L2=10) has the lowest CV MAE and cuts test MAE by about 29% versus extended linear regression. R² is explained variation relative to a mean benchmark, not classification accuracy. RMSE penalizes large errors more strongly than MAE.')
end()
start('Task 1 / Regression','Where predictions fail','Diagnostic evidence  •  Uncertainty and recommendations')
d=pd.read_csv(A/'regression_predictions.csv');fig,ax=axes();ax.scatter(d.actual/1e6,d.prediction/1e6,s=10,alpha=.45,color='#147d92');v=max(d.actual.max(),d.prediction.max())/1e6;ax.plot([0,v],[0,v],'--',color='#6a7380');ax.set(xlabel='Actual sale price ($ millions)',ylabel='Predicted price ($ millions)');figplot(fig,195)
para('Figure 1. Random sample of 900 holdout predictions. Points below the diagonal indicate underprediction. Extreme prices are harder to estimate.',small)
heading('Error heterogeneity and prediction intervals')
bands=sorted(r['bands'],key=lambda x:float(x['price_band'].split(',')[0].strip('(')))
tbl(['Actual price band ($)','N','MAE ($)','Mean bias ($)','Coverage'],[[x['price_band'],str(x['n']),f"{x['MAE']:,.0f}",f"{x['bias']:,.0f}",f"{x['coverage']:.1%}"] for x in bands],[166,49,93,102,103])
para('A separate calibration set gives a split-conformal absolute residual radius of $147,527 at a nominal 90% level. Observed test coverage is 89.4%, but falls to 68.9% for the highest price quartile. The constant-width interval is therefore not equally useful across property segments. Its finite-sample rationale requires exchangeability; grouped and potentially repeated sales weaken that assumption.')
heading('Recommendations and limits')
para('Use the selected model as a historical estimation aid, not a definitive valuation. Latitude, living area and grade were the leading permutation-importance features: location and condition matter, but this is predictive association, not causal effect. Request independent time-stamped sales and property IDs, validate on later periods and unseen neighbourhoods, and investigate segment-adaptive intervals. Avoid relying on the model for expensive or unusual homes without specialist review. No sale date is available, so market drift cannot be assessed.')
end()
start('Task 2 / Clustering','Segmenting country indicators','Unsupervised learning  •  Model selection and feature sensitivity')
para('<b>Client question.</b> Can socioeconomic indicators reveal useful country groupings for exploratory planning without presuming predefined development categories?')
heading('Representation and algorithms')
para('All 167 countries have complete observations across nine numerical indicators. Country names are identifiers. Income and GDP per capita were log-transformed to reduce right skew; all indicators were standardized to comparable variance. This reduces scale dominance but does not remove correlated indicator weighting.')
para('K-means minimizes within-cluster squared Euclidean distance, with 30 initializations. Ward hierarchical clustering merges groups that minimally increase within-group variance. Mean Shift estimates density modes with a bandwidth estimated at quantile 0.25. K-means and Ward were compared at k=2–6 in the same nine-dimensional representation (analysis.py).')
heading('Quantitative selection')
tbl(['Method','k','Silhouette','DB index','Min n','Stability ARI'],[[x['model'].split(' k=')[0],str(x['k']),f"{x['silhouette']:.3f}",f"{x['DB index']:.3f}",str(x['smallest cluster']),f"{x['stability ARI']:.3f}" if x['stability ARI'] is not None else 'Not tested'] for x in c['models']],[142,35,82,72,63,119])
para('A practical rule selected the highest silhouette among K-means/Ward candidates with at least five countries per group. K-means k=2 (0.355) beats other eligible models. Ward k=3 scores slightly higher (0.357) but isolates only three countries. Mean Shift yields four groups including a singleton; it was retained as a diagnostic comparison rather than a selection candidate. Stability is mean adjusted Rand index (ARI) over 20 refitted 80% country subsets, compared on shared members; 0.869 for selected K-means supports reproducibility but not ground truth.',small)
end()
start('Task 2 / Clustering','What the groups reveal','Country profiles  •  Interpretation and recommended next steps')
d=pd.read_csv(A/'country_clusters.csv');fig,ax=axes()
for label,g in d.groupby('group'): ax.scatter(g.PC1,g.PC2,s=24,alpha=.8,label=label)
ax.legend();ax.set(xlabel='PC1 (51.6% variance)',ylabel='PC2 (17.5% variance)');figplot(fig,185)
para('Figure 2. PCA projection explains 69.1% of transformed variance. Clustering used all nine features, not only these displayed coordinates.',small)
heading('Median group characteristics')
profiles=c['profiles']
tbl(['Indicator','Group 1 (62)','Group 2 (105)'],[[label,f"{profiles[0][key]:,.2f}",f"{profiles[1][key]:,.2f}"] for label,key in [('Child mortality','child_mort'),('Life expectancy','life_expec'),('Income','income'),('GDP per capita','gdpp'),('Total fertility','total_fer'),('Health spending','health')]], [185,164,164])
para('Group 1 has higher median child mortality and fertility, and lower income and life expectancy. Sierra Leone belongs to Group 1 in this supplied snapshot (child mortality 160, life expectancy 55). These are historical dataset indicators, not estimates of present-day conditions.')
heading('Sensitivity and client recommendation')
para('Using only GDP, income and exports at the selected k changes assignments substantially (ARI 0.392); omitting the income/GDP log transform changes them less (ARI 0.860). Economic-only segmentation misses health and demographic differences. Use the clusters to identify countries for deeper investigation of service needs, not to rank countries or allocate funding automatically. Review outliers individually, confirm indicator units and date, and consult current local evidence. Moderate silhouette indicates overlap; there is no externally validated country classification.')
end()
start('Task 3 / Classification','Predicting NBA career longevity','Rookie statistics  •  Common validation protocol')
para('<b>Client question.</b> How well can rookie-season statistics discriminate recorded careers of at least five years, and is a neural network justified?')
heading('Data and modelling')
para('The original 1,340 rows contain 12 exact duplicates and 11 missing three-point percentages. After duplicate removal, 1,328 rows remain; 62.0% are positive. Player name is excluded as a predictor but used to group records before stratified grouped splitting (1,062 development, 266 holdout). Within each fold, median imputation with missing indicators and standardization are fitted on training records only.')
para('Logistic regression estimates log-odds with an L2 penalty; Gaussian naive Bayes assumes conditional feature independence and Gaussian distributions; the MLP learns nonlinear feature interactions through ReLU hidden layers, regularization and early stopping. Three feature sets (scoring, balanced and all 19 statistics) and modest parameter grids were compared on identical five-fold development CV splits using ROC AUC (analysis.py).')
heading('Feature sets: development ROC AUC')
rows=[]
for name in ['Logistic regression','Gaussian naive Bayes','Neural network']:
 vals=[x for x in n['cv_features'] if x['model']==name]; rows.append([name]+[f"{x['CV ROC AUC']:.3f}" for x in vals])
tbl(['Model','Scoring','Balanced','All'],rows,[188,108,108,109])
heading('Holdout comparison at threshold 0.50')
tbl(['Model','Accuracy','Bal. acc.','AUC','AP','Brier'],[[x['model'],f"{x['accuracy']:.3f}",f"{x['balanced accuracy']:.3f}",f"{x['ROC AUC']:.3f}",f"{x['AP']:.3f}",f"{x['Brier']:.3f}"] for x in n['models']],[148,73,73,73,73,73])
para('Logistic regression with all features and C=1 wins development CV (AUC 0.761; SD 0.036). Its holdout AUC is 0.778 (name-group bootstrap 95% interval 0.722–0.831). All-feature models lead within each family; the tuned MLP (32,16 hidden units) does not beat logistic regression. Naive Bayes produces poorer probability estimates (Brier 0.370 versus 0.185), consistent with correlated statistics undermining its assumptions. A majority-prior baseline achieves 62.0% accuracy but only 0.50 balanced accuracy.')
end()
start('Task 3 / Classification','From probability to decisions','Threshold trade-offs  •  Recommendations and limitations')
d=pd.read_csv(A/'classification_predictions.csv');fig,axs=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
for model in d.columns[1:]:
 fpr,tpr,_=roc_curve(d.actual,d[model]);p,rec,_=precision_recall_curve(d.actual,d[model])
 axs[0].plot(fpr,tpr,label=model);axs[1].plot(rec,p,label=model)
axs[0].plot([0,1],[0,1],'--',color='gray');axs[1].axhline(d.actual.mean(),ls='--',color='gray')
axs[0].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC');axs[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall');axs[1].legend(fontsize=6)
figplot(fig,184)
para('Figure 3. Holdout ranking curves; AP reflects precision–recall performance and Brier measures probability error (lower is better).',small)
heading('Decision threshold analysis')
a=next(x for x in n['models'] if x['model']==n['selected']);b=n['threshold_metrics']
tbl(['Threshold','Precision','Recall','F1','Balanced acc.'],[['0.50',f"{a['precision']:.3f}",f"{a['recall']:.3f}",f"{a['F1']:.3f}",f"{a['balanced accuracy']:.3f}"],['0.58 (CV)',f"{b['precision']:.3f}",f"{b['recall']:.3f}",f"{b['F1']:.3f}",f"{b['balanced accuracy']:.3f}"]],[133,95,95,95,95])
para('The threshold of 0.58 was selected using development out-of-fold balanced accuracy. On the holdout it improves precision and balanced accuracy but misses more positive careers. The threshold is not cost-optimal for a real scouting decision. CV was also used to choose model settings, so its threshold assessment is not fully independent.')
heading('Predictor interpretation and practical limits')
para('Games played has the strongest absolute Spearman association with outcome (0.403), followed by field goals made (0.347) and points per game (0.347). In the fitted model, shuffling three-point makes and games played most reduces test AUC. Correlated features and playing opportunity may explain these associations; they do not establish causality. Recommend logistic regression as a transparent baseline, with human scouting review. Obtain cohort and injury data, verify five-year follow-up, test prospectively on newer seasons and check calibration across relevant subgroups before any operational use.')
para('<b>Scope:</b> post-assessment portfolio extension; Task 4 excluded. The datasets were previously explored, so internal holdouts are not independent external validation. AI assistance was used to improve and implement this revision. See README for data rights and reproduction instructions.',small)
end()
pdf.save()
