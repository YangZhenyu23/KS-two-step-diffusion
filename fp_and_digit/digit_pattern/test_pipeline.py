"""Offline tests for supervised particle MeanFlow; no dataset download required."""
import tempfile
import hashlib
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from deepparticle import DeepParticle, assignment_loss, train_corrector
from experiment import (TrainingPairs, generate, load_checkpoint, save_checkpoint, sliced_w2,
                        condition_for_class, plot_comparison)
from meanflow import MeanFlow
from mnist_particles import make_fixed_dataset, sample_stroke_particles, dataset_fingerprint, load_dataset
from objectives import meanflow_loss, sample_times
from rasterizer import GaussianRasterizer


def small_data():
    data = make_fixed_dataset(train_particles=256,test_particles=128,seed=4)
    for key in ('images','labels','mnist_indices','train_particles','test_particles'):
        data[key] = data[key][[1,0]]
    metadata = json.loads(str(data['metadata_json']))
    metadata.update(n_conditions=2,digits=[5,3],mnist_indices=[43245,7])
    data['metadata_json'] = np.array(json.dumps(metadata))
    data['metadata'] = metadata
    return data


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_fixed_references_and_preserved_five(self):
        a=make_fixed_dataset(train_particles=64,test_particles=32,seed=88)
        b=make_fixed_dataset(train_particles=64,test_particles=32,seed=89)
        self.assertEqual(a['labels'].tolist(),[3,5,7,8,9])
        self.assertEqual(a['mnist_indices'].tolist(),[7,43245,84,46,19])
        for key in ('images','labels','mnist_indices'):
            np.testing.assert_array_equal(a[key],b[key])
        self.assertFalse(np.array_equal(a['train_particles'],b['train_particles']))
        self.assertEqual(hashlib.sha256(a['images'][1].tobytes()).hexdigest(),
                         '36164b52ff5ad46247cee304f08069720d2d59f76f7300ac2190347d0c781f69')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                make_fixed_dataset(Path(tmp)/'missing.npz')

    def test_class_mapping_and_comparison_columns(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        data=make_fixed_dataset(train_particles=32,test_particles=16)
        for index,label in enumerate((3,5,7,8,9)):
            self.assertEqual(condition_for_class(data['labels'],label),index)
        with self.assertRaises(ValueError): condition_for_class(data['labels'],0)
        with self.assertRaises(ValueError): condition_for_class([5,5],5)
        sample=dict(particles=data['train_particles'],images=data['images'][:,None]/255.)
        fig=plot_comparison(data,sample,data['test_particles'])
        self.assertEqual(len(fig.axes),20)
        for col,label in enumerate((3,5,7,8,9)):
            self.assertEqual(fig.axes[col].get_title(),f'CLS:{label}')
            np.testing.assert_array_equal(fig.axes[col].images[0].get_array(),data['images'][col])
            np.testing.assert_array_equal(fig.axes[5+col].collections[0].get_offsets(),data['test_particles'][col])
            np.testing.assert_array_equal(fig.axes[10+col].collections[0].get_offsets(),sample['particles'][col])
            np.testing.assert_array_equal(fig.axes[15+col].images[0].get_array(),sample['images'][col,0])
        plt.close(fig)

    def test_two_step_training_checkpoint_and_figure(self):
        import matplotlib.pyplot as plt
        data = small_data()
        torch.manual_seed(77)
        mf = MeanFlow(2, width=16, depth=1)
        renderer = GaussianRasterizer()
        original = {k: v.clone() for k, v in mf.state_dict().items()}
        source = torch.randn(8, 2)
        classes = torch.arange(8) % 2
        torch.testing.assert_close(DeepParticle(2)(source, classes), source)
        torch.testing.assert_close(assignment_loss(source, source.flip(0)), torch.tensor(0.))
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(dp_steps=4, dp_batch_size=8, dp_learning_rate=1e-3,
                                   dp_displacement_weight=1e-3, seed=17, sampling_steps=2, output_dir=Path(tmp))
            model = train_corrector(mf, data, args)
            for key, value in mf.state_dict().items():
                self.assertTrue(torch.equal(value, original[key]))
            records = [json.loads(line) for line in (args.output_dir/'deepparticle_history.jsonl').read_text().splitlines()]
            self.assertEqual(sorted(r['class_label'] for r in records), [3, 3, 5, 5])
            self.assertFalse(torch.equal(model.corrector(source, classes), model.corrector(source, 1 - classes)))
            path = Path(tmp)/'two_step.pt'
            save_checkpoint(path, model, renderer, data, {'dp_steps':4, 'seed':17}, 1)
            restored, render2, _ = load_checkpoint(path)
            sample = generate(restored, render2, [0,1], particles=12, seed=19, sampling_steps=2)
            baseline = generate(mf, renderer, [0,1], particles=12, seed=19, sampling_steps=2)
            np.testing.assert_array_equal(sample['meanflow_particles'], baseline['particles'])
            expected = generate(model, renderer, [0,1], particles=12, seed=19, sampling_steps=2)
            np.testing.assert_array_equal(sample['particles'], expected['particles'])
            torch.testing.assert_close(torch.from_numpy(sample['images']), renderer(torch.from_numpy(sample['particles'])))
            fig = plot_comparison(data, sample, data['test_particles'])
            self.assertEqual(len(fig.axes), 10)
            self.assertEqual(fig.axes[6].texts[0].get_text(), 'Two-step particles')
            for col in range(2):
                np.testing.assert_array_equal(fig.axes[4+col].collections[0].get_offsets(), sample['meanflow_particles'][col])
                np.testing.assert_array_equal(fig.axes[6+col].collections[0].get_offsets(), sample['particles'][col])
            plt.close(fig)

    def test_stroke_support_jitter_and_orientation(self):
        image=np.zeros((28,28),np.uint8);image[3,23]=255
        points=sample_stroke_particles(image,1000,np.random.default_rng(5))
        columns=np.floor((points[:,0]+1)*14).astype(int)
        rows=np.floor((1-points[:,1])*14).astype(int)
        self.assertTrue((columns==23).all() and (rows==3).all())
        self.assertTrue((points>0).all())
        self.assertGreater(len(np.unique(points,axis=0)),990)
        center=np.array([2*23.5/28-1,1-2*3.5/28])
        self.assertLessEqual(float(np.abs(points-center).max()),0.45/14+1e-7)

    def test_brightness_weighting_and_empty_images(self):
        image=np.zeros((28,28),np.uint8);image[10,8]=51;image[10,18]=204
        points=sample_stroke_particles(image,20000,np.random.default_rng(77))
        left=(points[:,0]<0).mean()
        self.assertAlmostEqual(left,0.2,delta=0.015)
        with self.assertRaises(ValueError):
            sample_stroke_particles(np.zeros_like(image),10,np.random.default_rng())

    def test_subset_labels_and_independent_reference_clouds(self):
        data=small_data()
        self.assertEqual(data['labels'].tolist(),[5,3])
        self.assertFalse(np.array_equal(data['train_particles'][:,:128],data['test_particles']))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'particles.npz'
            np.savez_compressed(p,**{k:v for k,v in data.items() if k!='metadata'})
            restored=load_dataset(p)
            self.assertEqual(dataset_fingerprint(restored),dataset_fingerprint(data))

    def test_independent_coupling_and_prior_refresh(self):
        pairs=TrainingPairs(small_data(),'cpu',17,batch_size=12000,refresh_every=2)
        a,x,c=pairs.next();b,y,d=pairs.next()
        torch.testing.assert_close(a,b)
        self.assertFalse(torch.equal(x,y))
        self.assertFalse(torch.equal(c,d))
        self.assertFalse(torch.equal(a,pairs.next()[0]))
        self.assertAlmostEqual(float(a.mean()),0,delta=0.03)
        self.assertAlmostEqual(float(a.std()),1,delta=0.03)
        self.assertLess(abs(np.corrcoef(a[:,0].numpy(),x[:,0].numpy())[0,1]),0.04)

    def test_known_meanflow_identity(self):
        model=MeanFlow(2,width=16,depth=1)
        with torch.no_grad():model.head.weight.zero_();model.head.bias.zero_()
        e=torch.randn(100,2);x=e*0.45;c=torch.arange(100)%2
        loss,_=meanflow_loss(model,e,x,c,torch.Generator().manual_seed(3),adaptive_power=0)
        self.assertLess(float(loss.detach()),1e-10)
        loss.backward()
        torch.testing.assert_close(model.sample(e,c,steps=16),x,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(model.sample(e,c,steps=1),x,atol=1e-6,rtol=1e-6)
        self.assertIsNotNone(model.head.weight.grad)

    def test_diagonal_is_flow_matching_and_observations_matter(self):
        model=MeanFlow(1,width=16,depth=1)
        e=torch.randn(40,2);x=torch.randn(40,2)*0.2+0.5;c=torch.zeros(40,dtype=torch.long)
        t=torch.full((40,1),0.3);z=(1-t)*x+t*e
        expected=(model(z,t,t,c)-(e-x)).square().sum(-1).mean()
        loss,_=meanflow_loss(model,e,x,c,torch.Generator().manual_seed(5),adaptive_power=0,r=t,t=t)
        torch.testing.assert_close(expected,loss)
        loss.backward()
        self.assertGreater(float(model.condition_embedding.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.head.weight.grad.abs().sum()),0)

    def test_time_sampler_and_renderer(self):
        r,t=sample_times(20000,torch.Generator().manual_seed(1),'cpu')
        self.assertTrue(((r<=t)&(r>=0)&(t<=1)).all())
        self.assertAlmostEqual(float((r==t).float().mean()),0.75,delta=0.02)
        ru,tu=sample_times(20000,torch.Generator().manual_seed(2),
                           "cpu",distribution="uniform",endpoint_fraction=0.5)
        self.assertAlmostEqual(float(((ru==0)&(tu==1)).float().mean()),0.125,delta=0.015)
        diagonal=ru==tu
        self.assertAlmostEqual(float(diagonal.float().mean()),0.75,delta=0.02)
        self.assertAlmostEqual(float(tu[diagonal].mean()),0.5,delta=0.02)
        renderer=GaussianRasterizer(resolution=7).double()
        points=torch.tensor([[[-.3,.2],[.1,-.2]]],dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(renderer,(points,),atol=1e-5))
        torch.testing.assert_close(renderer(points),renderer(points.repeat(1,2,1)))
        torch.testing.assert_close(renderer(points),renderer(points.flip(1)))

    def test_checkpoint_and_fresh_inference(self):
        data=small_data();model=MeanFlow(2,width=16,depth=2,spatial_frequencies=3);renderer=GaussianRasterizer()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'meanflow.pt'
            save_checkpoint(path,model,renderer,data,{'seed':88},1)
            restored,render2,saved=load_checkpoint(path)
            a=generate(model,renderer,[0,1],particles=64,seed=100)
            b=generate(restored,render2,[0,1],particles=64,seed=100)
            np.testing.assert_array_equal(a['particles'],b['particles'])
            fresh1=generate(restored,render2,[0],particles=64)
            fresh2=generate(restored,render2,[0],particles=64)
            self.assertNotEqual(fresh1['seed'],fresh2['seed'])
            self.assertFalse(np.array_equal(fresh1['source'],fresh2['source']))
            self.assertEqual(saved['labels'].tolist(),[5,3])
            with self.assertRaises(ValueError):generate(restored,render2,[2])
            torch.save({'format_version':1},Path(tmp)/'old.pt')
            with self.assertRaises(ValueError):load_checkpoint(Path(tmp)/'old.pt')

    def test_sliced_distance(self):
        rng=np.random.default_rng(22);a=rng.normal(size=(100,2))
        self.assertEqual(sliced_w2(a,a,rng),0)
        self.assertGreater(sliced_w2(a,a+np.array([1,0]),rng),0.5)


if __name__=='__main__':
    unittest.main(verbosity=2)
