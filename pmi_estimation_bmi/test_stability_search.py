"""check the diagnostic preserves the selected models and stock training math."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from bmi.estimators.neural._basic_training import basic_training
from pmi_estimation_bmi.critics import make_critic, OBJECTIVES
from pmi_estimation_bmi.evaluation import validation_objective
from pmi_estimation_bmi.stability_search import SigmoidRepresentation, train
from pmi_estimation_bmi.run import train_model

class StabilityTests(unittest.TestCase):
    def test_model_and_gradient_parity(self):
        cfg=OmegaConf.load(Path(__file__).parent/'config/suite.yaml')
        arch=OmegaConf.create(dict(hidden=[8,32],output=8,hidden_activation='relu',output_activation='identity',normalize=True,score_scale=10.0))
        key=jax.random.PRNGKey(2)
        original,_=make_critic('sigmi',key,2,1,cfg.critic,16)
        candidate=SigmoidRepresentation(key,2,1,arch,16)
        x=jax.random.normal(key,(16,2));y=jax.random.normal(key,(16,1))
        for a,b in zip(jax.tree_util.tree_leaves(original),jax.tree_util.tree_leaves(candidate)):
            np.testing.assert_array_equal(a,b)
        for obj in [OBJECTIVES['sigmi'],OBJECTIVES['infonce']]:
            np.testing.assert_allclose(obj(original,x,y),obj(candidate,x,y),atol=1e-6)
            for a,b in zip(jax.tree_util.tree_leaves(eqx.filter_grad(obj)(original,x,y)),jax.tree_util.tree_leaves(eqx.filter_grad(obj)(candidate,x,y))):
                np.testing.assert_allclose(a,b,atol=2e-6)

    def test_stock_loop_and_best_checkpoint(self):
        # Isolate loop equivalence from shape/compiler-dependent tensor-core rounding.
        with jax.default_matmul_precision('float32'):
            cfg=OmegaConf.create(dict(train=dict(steps=8,log_every=2),search=dict(batch_size=4)))
            base=OmegaConf.load(Path(__file__).parent/'config/suite.yaml')
            key=jax.random.PRNGKey(3)
            x=np.arange(20,dtype=np.float32).reshape(-1,1)/20
            data=dict(x=x,y=x[::-1].copy(),train_indices=np.arange(10),test_indices=np.arange(10,20))
            arm=OmegaConf.create(dict(method='infonce',learning_rate=.1,patience=100,min_steps=0))
            model,_=make_critic('infonce',key,1,1,base.critic,4)
            with TemporaryDirectory() as temporary:
                d=Path(temporary)
                best,meta=train(model,arm,data,key,cfg,d)
                log,last=basic_training(key,model,OBJECTIVES['infonce'],jnp.asarray(data['x'][:10]),jnp.asarray(data['y'][:10]),mi_formula_test=validation_objective('infonce',4),xs_test=jnp.asarray(data['x'][10:]),ys_test=jnp.asarray(data['y'][10:]),batch_size=4,max_n_steps=8,test_every_n_steps=2,early_stopping=False,learning_rate=.1,verbose=False)
                np.testing.assert_allclose(meta['validation_objective'],log._mi_test_history,atol=2e-6)
                restored=eqx.tree_deserialise_leaves(d/'last.eqx',model)
                for a,b in zip(jax.tree_util.tree_leaves(restored),jax.tree_util.tree_leaves(last)):
                    np.testing.assert_allclose(a,b,atol=2e-6)
                score=validation_objective('infonce',4)(best,jnp.asarray(data['x'][10:]),jnp.asarray(data['y'][10:]))
                np.testing.assert_allclose(score,meta['best_validation_objective'],atol=2e-6)
                self.assertEqual(meta['best_step'],max(meta['validation_objective'],key=lambda x:x[1])[0])

    def test_production_matches_confirmed_training(self):
        cfg=OmegaConf.load(Path(__file__).parent/'config/suite.yaml')
        cfg.train.steps=8
        cfg.train.log_every=2
        cfg.search=OmegaConf.create(dict(batch_size=4))
        key=jax.random.PRNGKey(3)
        x=np.arange(20,dtype=np.float32).reshape(-1,1)/20
        data=dict(x=x,y=x[::-1].copy(),train_indices=np.arange(10),test_indices=np.arange(10,20))
        arm=OmegaConf.create(dict(method='sigmi',learning_rate=.01,patience=8,min_steps=1000))
        model,_=make_critic('sigmi',key,1,1,cfg.critic,4)
        with TemporaryDirectory() as temporary, jax.default_matmul_precision('float32'):
            a,b=Path(temporary)/'search',Path(temporary)/'production'
            a.mkdir();b.mkdir()
            expected,em=train(model,arm,data,key,cfg,a)
            actual,am=train_model(model,'sigmi',data,cfg,4,key,b)
            self.assertEqual(em['best_step'],am['best_step'])
            np.testing.assert_allclose(em['validation_objective'],am['validation_objective'],atol=2e-6)
            for x,y in zip(jax.tree_util.tree_leaves(expected),jax.tree_util.tree_leaves(actual)):
                np.testing.assert_allclose(x,y,atol=2e-6)

if __name__=='__main__':
    unittest.main()
