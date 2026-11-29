"""Class-conditioned DeepParticle refinement of frozen MeanFlow samples."""
import json

import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from tqdm.auto import tqdm


class DeepParticle(nn.Module):
    """Residual corrector initialized to the identity for every class."""
    def __init__(self, n_conditions, width=64, depth=4, condition_dim=16, scale=0.1):
        super().__init__()
        self.config = dict(n_conditions=n_conditions, width=width, depth=depth,
                           condition_dim=condition_dim, scale=scale)
        self.scale = scale
        self.embedding = nn.Embedding(n_conditions, condition_dim)
        self.input = nn.Sequential(nn.Linear(2 + condition_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU())
            for _ in range(depth)
        )
        self.head = nn.Linear(width, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, points, condition):
        hidden = self.input(torch.cat((points, self.embedding(condition)), dim=-1))
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return points + self.scale * self.head(hidden)


class TwoStep(nn.Module):
    """Compose the two stages, passing the same class indices to both."""
    def __init__(self, meanflow, corrector):
        super().__init__()
        self.meanflow = meanflow
        self.corrector = corrector
        self.n_conditions = meanflow.n_conditions

    def sample(self, source, condition, steps=16):
        return self.corrector(self.meanflow.sample(source, condition, steps), condition)


def assignment_loss(points, target):
    """Exact empirical W2 squared for two equally sized, uniformly weighted clouds."""
    cost = cdist(points.detach().cpu().numpy(), target.detach().cpu().numpy(), 'sqeuclidean')
    rows, cols = linear_sum_assignment(cost)
    return (points[rows] - target[cols]).square().sum(dim=-1).mean()


def train_corrector(meanflow, data, args):
    meanflow.eval().requires_grad_(False)
    device = next(meanflow.parameters()).device
    corrector = DeepParticle(meanflow.n_conditions).to(device)
    optimizer = torch.optim.Adam(corrector.parameters(), lr=args.dp_learning_rate)
    targets = torch.as_tensor(data['train_particles'], device=device)
    rng = torch.Generator(device=device).manual_seed(args.seed + 4)
    size = args.dp_batch_size
    with (args.output_dir / 'deepparticle_history.jsonl').open('w') as history:
        bar = tqdm(range(args.dp_steps), desc='DeepParticle', unit='update')
        for step in bar:
            # Visit every class once per cycle and reshuffle the next cycle.
            offset = step % meanflow.n_conditions
            if offset == 0:
                order = torch.randperm(meanflow.n_conditions, generator=rng, device=device)
            idx = order[offset]
            condition = idx.expand(size)
            target_ids = torch.randint(targets.shape[1], (size,), device=device, generator=rng)
            target = targets[idx, target_ids]
            source = torch.randn(size, 2, device=device, generator=rng)
            with torch.no_grad():
                first = meanflow.sample(source, condition, steps=args.sampling_steps)
            points = corrector(first, condition)
            transport = assignment_loss(points, target)
            displacement = (points - first).square().sum(dim=-1).mean()
            loss = transport + args.dp_displacement_weight * displacement
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite DeepParticle loss at update {step + 1}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(corrector.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            record = dict(step=step + 1, class_label=int(data['labels'][idx.item()]),
                          loss=loss.item(), w2_squared=transport.item(),
                          mean_squared_displacement=displacement.item())
            history.write(json.dumps(record, allow_nan=False) + '\n')
            bar.set_postfix(loss=f"{record['loss']:.5f}", refresh=False)
    return TwoStep(meanflow, corrector).eval()
