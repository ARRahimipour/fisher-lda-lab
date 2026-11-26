import unittest
import numpy as np
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from src import FisherLDA


class TestFisher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X,y=load_iris(return_X_y=True)
        cls.X,cls.T,cls.y,cls.t=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        cls.model=FisherLDA(2).fit(cls.X,cls.y)

    def test_scatter_decomposition(self):
        m=self.model; centered=self.X-self.X.mean(axis=0)
        np.testing.assert_allclose(m.Sw_+m.Sb_,centered.T@centered,atol=1e-10)

    def test_generalized_eigen_equation(self):
        m=self.model
        np.testing.assert_allclose(m.Sb_@m.W_,(m.Sw_@m.W_)*m.eigenvalues_,atol=1e-10)
        np.testing.assert_allclose(m.W_.T@m.Sw_@m.W_,np.eye(2),atol=1e-10)

    def test_reference_predictions_and_probabilities(self):
        ref=LinearDiscriminantAnalysis(solver='eigen').fit(self.X,self.y)
        np.testing.assert_array_equal(ref.predict(self.T),self.model.predict(self.T))
        np.testing.assert_allclose(ref.predict_proba(self.T),self.model.predict_proba(self.T),atol=1e-10)
        np.testing.assert_allclose(ref.explained_variance_ratio_,self.model.explained_ratio_,atol=1e-10)

    def test_probability_normalization(self):
        p=self.model.predict_proba(self.T)
        self.assertTrue((p>=0).all()); np.testing.assert_allclose(p.sum(axis=1),1)

    def test_binary_limit(self):
        mask=self.y!=2; m=FisherLDA().fit(self.X[mask],self.y[mask])
        self.assertEqual(m.transform(self.T).shape,(30,1))
        w=np.linalg.solve(m.Sw_,m.means_[1]-m.means_[0]); v=m.W_[:,0]
        self.assertAlmostEqual(abs(np.dot(w,v)/np.linalg.norm(w)/np.linalg.norm(v)),1.)

    def test_one_component(self):
        m=FisherLDA(1).fit(self.X,self.y)
        self.assertEqual(m.transform(self.T).shape,(30,1)); self.assertLessEqual(m.explained_ratio_.sum(),1.)

    def test_singular_scatter_and_regularization(self):
        X=np.column_stack([self.X,np.zeros(len(self.X))]); T=np.column_stack([self.T,np.zeros(len(self.T))])
        with self.assertRaises(ValueError): FisherLDA().fit(X,self.y)
        m=FisherLDA(alpha=.1).fit(X,self.y); self.assertTrue(np.isfinite(m.predict_proba(T)).all())

    def test_invalid_components(self):
        with self.assertRaises(ValueError): FisherLDA(3).fit(self.X,self.y)

    def test_training_mean_only(self):
        np.testing.assert_allclose(self.model.mean_,self.X.mean(axis=0))

if __name__=='__main__': unittest.main()
