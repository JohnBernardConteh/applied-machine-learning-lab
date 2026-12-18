import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score
from analysis import cls_metrics
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'artifacts'
def meta(name):return json.loads((A/(name+'.json')).read_text())
class ArtifactTests(unittest.TestCase):
    def test_regression_selection(self):
        m=meta('regression')
        self.assertEqual(m['selected'],min(m['models'],key=lambda r:r['CV MAE'])['model'])
        model=joblib.load(A/'regression.joblib')
        self.assertTrue(np.isfinite(model.predict(pd.DataFrame([m['defaults']]))).all())
        self.assertTrue(0<=m['test_coverage']<=1)
    def test_clusters(self):
        m=meta('clustering');d=pd.read_csv(A/'country_clusters.csv')
        self.assertEqual(len(d),m['audit']['rows'])
        self.assertEqual(d.country.nunique(),len(d))
        self.assertEqual(d.group.nunique(),next(r['k'] for r in m['models'] if r['model']==m['selected']))
        self.assertGreaterEqual(d.group.value_counts().min(),5)
    def test_classification(self):
        m=meta('classification');d=pd.read_csv(A/'classification_predictions.csv')
        self.assertEqual(len(d),m['audit']['test'])
        r=next(r for r in m['models'] if r['model']==m['selected'])
        self.assertAlmostEqual(roc_auc_score(d.actual,d[m['selected']]),r['ROC AUC'])
        self.assertAlmostEqual(cls_metrics(d.actual,d[m['selected']],m['threshold'])['F1'],m['threshold_metrics']['F1'])
        p=joblib.load(A/'classification.joblib').predict_proba(pd.DataFrame([m['defaults']]))
        self.assertTrue(np.allclose(p.sum(axis=1),1))
        self.assertTrue(((p>=0)&(p<=1)).all())
if __name__=='__main__':unittest.main()
