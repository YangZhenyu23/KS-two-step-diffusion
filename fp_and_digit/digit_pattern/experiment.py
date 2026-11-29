"""Classifier-free sampling, checkpoints, plots and particle-distance diagnostics."""
import json
from pathlib import Path
import secrets
import numpy as np
import torch

from deepparticle import DeepParticle, TwoStep

from meanflow import MeanFlow
from mnist_particles import dataset_fingerprint
from rasterizer import GaussianRasterizer


CHECKPOINT_VERSION = 2


def condition_for_class(labels, class_label):
    """Map a public digit class to its single internal embedding index."""
    matches = np.flatnonzero(np.asarray(labels) == class_label)
    if len(matches) != 1:
        raise ValueError(f'CLS:{class_label} must have exactly one reference; available classes: {list(map(int, labels))}')
    return int(matches[0])


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use auto, cpu, cuda, or cuda:N.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu.")
    return device


class TrainingPairs:
    """Independent random coupling: no correspondence, matching, sorting or OT."""
    def __init__(self, data, device, seed, batch_size=2048, refresh_every=1):
        if min(batch_size, refresh_every) < 1:
            raise ValueError("batch_size and refresh_every must be positive.")
        self.targets = torch.as_tensor(data['train_particles'], dtype=torch.float32, device=device)
        self.source_rng = torch.Generator(device=device).manual_seed(seed + 1)
        self.target_rng = torch.Generator(device=device).manual_seed(seed + 2)
        self.device, self.batch_size, self.refresh_every = device, batch_size, refresh_every
        self.calls, self.source = 0, None

    def next(self):
        if self.calls % self.refresh_every == 0:
            self.source = torch.randn(self.batch_size, 2, generator=self.source_rng, device=self.device)
        condition = torch.randint(len(self.targets), (self.batch_size,), generator=self.target_rng, device=self.device)
        index = torch.randint(self.targets.shape[1], (self.batch_size,), generator=self.target_rng, device=self.device)
        self.calls += 1
        return self.source, self.targets[condition, index], condition


def save_checkpoint(path, model, renderer, data, config, step):
    combined = isinstance(model, TwoStep)
    mf = model.meanflow if combined else model
    saved = dict(format_version=CHECKPOINT_VERSION, method='supervised_meanflow_mnist_particles',
                 model_config=mf.config, renderer_config=renderer.config,
                 model=mf.state_dict(), train_config=config, step=step,
                 dataset_sha256=dataset_fingerprint(data),
                 labels=torch.as_tensor(data['labels']), mnist_indices=torch.as_tensor(data['mnist_indices']),
                 reference_images=torch.as_tensor(data['images']), dataset_metadata=data['metadata'])
    if combined:
        saved.update(format_version=3, method='two_step_mnist_particles',
                     corrector_config=model.corrector.config, corrector=model.corrector.state_dict(),
                     dp_step=config['dp_steps'])
    torch.save(saved, path)


def load_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    signature = (saved.get('format_version'), saved.get('method'))
    combined = signature == (3, 'two_step_mnist_particles')
    if not combined and signature != (CHECKPOINT_VERSION, 'supervised_meanflow_mnist_particles'):
        raise ValueError('Unsupported MNIST-particle checkpoint.')
    model = MeanFlow(**saved['model_config']).to(device)
    # Spatial scales are derived from configuration, not trained parameters.
    state = dict(saved['model'])
    state.pop('spatial_scales', None)
    model.load_state_dict(state)
    if combined:
        corrector = DeepParticle(**saved['corrector_config']).to(device)
        if corrector.embedding.num_embeddings != model.n_conditions:
            raise ValueError('Stage I and Stage II have different class counts.')
        corrector.load_state_dict(saved['corrector'])
        model = TwoStep(model, corrector)
    model.eval()
    renderer = GaussianRasterizer(**saved['renderer_config']).to(device)
    if len(saved['labels']) != model.n_conditions:
        raise ValueError('Checkpoint condition metadata is inconsistent.')
    return model, renderer, saved


@torch.no_grad()
def generate(model, renderer, image_ids=None, particles=2048, seed=None, trials=1, sampling_steps=16, progress=False):
    """Fresh N(0,I_2) sources; a shared image ID within each ensemble.

    If IDs are omitted, choose them randomly. Default entropy seed changes on
    every call; an explicit seed deliberately enables reproducibility.
    The progress argument is retained for callers. Generation is silent.
    """
    if particles < 1 or trials < 1:
        raise ValueError('particles and trials must be positive.')
    seed = secrets.randbits(63) if seed is None else int(seed)
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    if image_ids is None:
        ids = torch.randint(model.n_conditions, (trials,), generator=rng, device=device)
    else:
        ids = torch.as_tensor(image_ids, dtype=torch.long, device=device).flatten()
        if len(ids) == 0 or ((ids < 0) | (ids >= model.n_conditions)).any():
            raise ValueError('image_ids must identify images seen during training.')
    source = torch.randn(len(ids), particles, 2, generator=rng, device=device)
    condition = ids[:, None].expand(-1, particles)
    combined = isinstance(model, TwoStep)
    mf = model.meanflow if combined else model
    first_clouds, final_clouds, images = [], [], []
    for i in range(len(ids)):
        first = mf.sample(source[i], condition[i], steps=sampling_steps)
        points = model.corrector(first, condition[i]) if combined else first
        if combined:
            first_clouds.append(first.cpu().numpy())
        final_clouds.append(points.cpu().numpy())
        images.append(renderer(points.unsqueeze(0))[0].cpu().numpy())
    result = dict(seed=seed, sampling_steps=sampling_steps, image_ids=ids.cpu().numpy(),
                  source=source.cpu().numpy(), particles=np.stack(final_clouds), images=np.stack(images))
    if combined:
        result['meanflow_particles'] = np.stack(first_clouds)
    return result


def plot_generation(sample, labels, sample_index=0):
    """Two views of exactly the same generated particles; suitable for notebooks."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7))
    points = sample['particles'][sample_index]
    image_id = int(sample['image_ids'][sample_index])
    axes[0].scatter(points[:, 0], points[:, 1], s=2, c='black', linewidths=0, alpha=0.7)
    axes[0].set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal', title='Generated particles')
    axes[1].imshow(sample['images'][sample_index, 0], cmap='gray', vmin=0, vmax=1,
                   extent=(-1, 1, -1, 1), origin='upper', interpolation='nearest')
    axes[1].set(title='Pixelized particle density', aspect='equal')
    for ax in axes:
        ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.suptitle(f'CLS:{int(labels[image_id])} | {len(points)} particles | {sample["sampling_steps"]} steps')
    fig.tight_layout()
    return fig


def plot_comparison(data, sample, references, start=0, stop=None):
    """Each class occupies a column; show the intermediate particles when a corrector is present."""
    import matplotlib.pyplot as plt
    stop = len(data['images']) if stop is None else stop
    point_rows = [('Target particles', references),
                  ('MeanFlow particles', sample.get('meanflow_particles', sample['particles']))]
    if 'meanflow_particles' in sample:
        point_rows.append(('Two-step particles', sample['particles']))
    titles = ['Fixed reference', *(title for title, _ in point_rows), 'Pixelized generation']
    fig, axes = plt.subplots(len(titles), stop-start, figsize=(2.7*(stop-start), 2.65*len(titles)), squeeze=False)
    for col, idx in enumerate(range(start, stop)):
        axes[0, col].imshow(data['images'][idx], cmap='gray', vmin=0, vmax=255)
        axes[0, col].set_title(f'CLS:{int(data["labels"][idx])}', fontsize=14)
        for row, (_, clouds) in enumerate(point_rows, start=1):
            cloud = clouds[idx]
            axes[row, col].scatter(cloud[:, 0], cloud[:, 1], s=1, color='black', linewidths=0)
            axes[row, col].set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal')
        axes[-1, col].imshow(sample['images'][idx, 0], cmap='gray', vmin=0, vmax=1)
    for row, title in enumerate(titles):
        axes[row, 0].text(-0.12, 0.5, title, rotation=90, va='center', ha='center',
                          transform=axes[row, 0].transAxes, fontsize=12)
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    return fig


def sliced_w2(a, b, rng, projections=128):
    """Monte Carlo sliced W2 in [-1,1] coordinates; not the full 2D W2."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
        raise ValueError('sliced_w2 expects two matching [N,2] clouds.')
    directions = rng.normal(size=(2, projections))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    return float(np.sqrt(np.mean((np.sort(a @ directions, axis=0) - np.sort(b @ directions, axis=0))**2)))


@torch.no_grad()
def evaluate(model, renderer, data, output_dir=None, particles=2048, seed=None, sampling_steps=16):
    sample = generate(model, renderer, np.arange(model.n_conditions), particles, seed, sampling_steps=sampling_steps)
    sample['class_labels'] = np.asarray(data['labels'])[sample['image_ids']]
    rng = np.random.default_rng(sample['seed'])
    references = np.stack([cloud[rng.choice(len(cloud), particles, replace=True)]
                           for cloud in data['test_particles']])
    records = []
    combined = 'meanflow_particles' in sample
    for index in range(model.n_conditions):
        # All stages use the same reference sample and projection directions.
        projection_seed = int(rng.integers(2**63 - 1))
        def distance(points):
            return sliced_w2(points, references[index], np.random.default_rng(projection_seed))

        generated = sample['particles'][index]
        final_distance = distance(generated)
        label = int(data['labels'][index])
        record = dict(condition_index=index, class_label=label, digit=label,
                      mnist_index=int(data['mnist_indices'][index]), sliced_w2=final_distance,
                      prior_sliced_w2=distance(sample['source'][index]),
                      outside_fraction=float((np.abs(generated) > 1).any(axis=-1).mean()))
        if combined:
            record.update(meanflow_sliced_w2=distance(sample['meanflow_particles'][index]),
                          two_step_sliced_w2=final_distance)
        records.append(record)
    metrics = dict(seed=sample['seed'], particles=particles, sampling_steps=sampling_steps, conditions=records,
                   mean_sliced_w2=float(np.mean([x['sliced_w2'] for x in records])),
                   mean_prior_sliced_w2=float(np.mean([x['prior_sliced_w2'] for x in records])),
                   scope='Independent source and held-out particles from selected images; not unseen-image generalization')
    if combined:
        metrics['mean_meanflow_sliced_w2'] = float(np.mean([r['meanflow_sliced_w2'] for r in records]))
        metrics['mean_two_step_sliced_w2'] = metrics['mean_sliced_w2']
    if output_dir is not None:
        output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output/'samples.npz', **sample, reference_particles=references)
        (output/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
        import matplotlib.pyplot as plt
        for start in range(0, model.n_conditions, 5):
            fig = plot_comparison(data, sample, references, start, min(start+5, model.n_conditions))
            fig.savefig(output/f'comparison_{start//5+1:02d}.png', dpi=150); plt.close(fig)
        fig = plot_generation(sample, data['labels'])
        fig.savefig(output/'preview.png', dpi=160); plt.close(fig)
    return metrics
