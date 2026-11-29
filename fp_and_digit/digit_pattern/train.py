"""Train class-conditioned MeanFlow and DeepParticle on MNIST stroke particles."""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from tqdm.auto import tqdm

from deepparticle import train_corrector

from experiment import TrainingPairs, evaluate, resolve_device, save_checkpoint
from meanflow import MeanFlow
from mnist_particles import load_dataset, dataset_fingerprint
from objectives import meanflow_loss
from rasterizer import GaussianRasterizer

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'mnist_data'/'particles.npz')
    p.add_argument('--output-dir', type=Path, default=ROOT/'runs'/'mnist_meanflow')
    p.add_argument('--device', default='auto')
    p.add_argument('--steps', type=int, default=12000)
    p.add_argument('--dp-steps', type=int, default=250, help='Total DeepParticle updates across classes.')
    p.add_argument('--dp-batch-size', type=int, default=128, help='Particles per class-specific OT solve.')
    p.add_argument('--dp-learning-rate', type=float, default=1e-4)
    p.add_argument('--dp-displacement-weight', type=float, default=1e-3)
    p.add_argument('--batch-size', type=int, default=2048, help='Total independent particle pairs per update.')
    p.add_argument('--refresh-every', type=int, default=1, help='Prior refresh period; targets are redrawn every update.')
    p.add_argument('--learning-rate', type=float, default=0.001)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--spatial-frequencies', type=int, default=3)
    p.add_argument('--time-distribution', choices=['logit_normal','uniform'], default='uniform')
    p.add_argument('--endpoint-fraction', type=float, default=0.5, help='Fraction of off-diagonal pairs fixed to r=0,t=1.')
    p.add_argument('--diagonal-probability', type=float, default=0.75)
    p.add_argument('--adaptive-power', type=float, default=0.0, help='Paper adaptive MSE power; zero gives plain MSE.')
    p.add_argument('--bandwidth-pixels', type=float, default=0.65)
    p.add_argument('--ink-scale', type=float, default=0.8)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--eval-particles', type=int, default=2048)
    p.add_argument('--sampling-steps', type=int, default=16, help='MeanFlow updates in evaluation; 1 enables one-step sampling.')
    p.add_argument('--seed', type=int, default=88)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    for key in ('steps','dp_steps','dp_batch_size','batch_size','refresh_every','width','depth','log_every','eval_every','eval_particles','sampling_steps','threads'):
        if getattr(args,key) < 1: p.error(f'{key} must be positive')
    if args.learning_rate <= 0 or not 0 <= args.diagonal_probability <= 1 or not 0 <= args.adaptive_power <= 1:
        p.error('Invalid learning rate or loss parameters')
    if args.spatial_frequencies < 0 or not 0 <= args.endpoint_fraction <= 1:
        p.error('Invalid spatial frequencies or endpoint fraction')
    if not math.isfinite(args.dp_learning_rate) or args.dp_learning_rate <= 0:
        p.error('dp-learning-rate must be finite and positive')
    if not math.isfinite(args.dp_displacement_weight) or args.dp_displacement_weight < 0:
        p.error('dp-displacement-weight must be finite and nonnegative')
    return args


def main():
    args = parse_args()
    data = load_dataset(args.data)
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = MeanFlow(len(data['images']), width=args.width, depth=args.depth, spatial_frequencies=args.spatial_frequencies).to(device)
    renderer = GaussianRasterizer(bandwidth_pixels=args.bandwidth_pixels, ink_scale=args.ink_scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    # Smoothly decay the learning rate across the full run.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.learning_rate*0.1)
    pairs = TrainingPairs(data, device, args.seed, args.batch_size, args.refresh_every)
    time_rng = torch.Generator(device=device).manual_seed(args.seed+3)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config['dataset_sha256'] = dataset_fingerprint(data)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    start = time.monotonic()
    with (args.output_dir/'history.jsonl').open('w') as history:
        bar = tqdm(range(1, args.steps + 1), desc='MeanFlow', unit='update')
        for step in bar:
            model.train()
            source,target,condition = pairs.next()
            loss, details = meanflow_loss(model,source,target,condition,time_rng,
                                         args.diagonal_probability,args.adaptive_power,
                                         time_distribution=args.time_distribution, endpoint_fraction=args.endpoint_fraction)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at step {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                record = {k:float(v) for k,v in details.items()}
                record.update(step=step,loss=float(loss.detach()),grad_norm=float(norm),
                              learning_rate=optimizer.param_groups[0]['lr'],elapsed_seconds=time.monotonic()-start)
                # Missing same/off-diagonal groups are represented as null, not nonstandard JSON NaN.
                record = {k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in record.items()}
                history.write(json.dumps(record,allow_nan=False)+'\n'); history.flush()
                bar.set_postfix(loss=f"{record['loss']:.5f}", raw_MSE=f"{record['raw_mse']:.5f}", refresh=False)
            if step % args.eval_every == 0 and step != args.steps:
                model.eval()
                result = evaluate(model,renderer,data,args.output_dir/f'validation_{step:06d}',
                                  particles=args.eval_particles,seed=args.seed+10000+step,sampling_steps=args.sampling_steps)
                tqdm.write(f"Fresh-particle sliced W2={result['mean_sliced_w2']:.5f}")
    model.eval()
    save_checkpoint(args.output_dir/'meanflow.pt',model,renderer,data,config,args.steps)
    pipeline = train_corrector(model, data, args)
    save_checkpoint(args.output_dir/'two_step.pt',pipeline,renderer,data,config,args.steps)
    result = evaluate(pipeline,renderer,data,args.output_dir/'test',particles=args.eval_particles,sampling_steps=args.sampling_steps)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
