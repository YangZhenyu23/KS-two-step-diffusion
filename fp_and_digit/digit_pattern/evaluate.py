"""Fresh particle generation and optional reference comparison; no classifier."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
from experiment import load_checkpoint, resolve_device, generate, plot_generation, evaluate, condition_for_class
from mnist_particles import load_dataset, dataset_fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--data',type=Path,help='Optional exact training dataset for comparisons across all classes.')
    p.add_argument('--digit','--class-label',dest='digit',type=int,help='Select CLS:3,5,7,8,9; otherwise choose a known class randomly.')
    p.add_argument('--particles',type=int,default=2048)
    p.add_argument('--trials',type=int,default=4)
    p.add_argument('--sampling-steps',type=int,help='MeanFlow sampling steps (default: value used during training).')
    p.add_argument('--device',default='auto')
    p.add_argument('--seed',type=int,help='Omit for new independent randomness on each invocation.')
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    if min(args.particles,args.trials,args.threads)<1 or (args.sampling_steps is not None and args.sampling_steps < 1): p.error('Counts must be positive.')
    if args.data and args.digit is not None: p.error('Use --data for all-class comparisons or --digit for generation.')
    torch.set_num_threads(args.threads)
    model,renderer,saved=load_checkpoint(args.checkpoint,resolve_device(args.device))
    if args.sampling_steps is None:
        args.sampling_steps = saved['train_config'].get('sampling_steps', 16)
    if args.seed == saved['train_config']['seed']+1: p.error('Use a test seed distinct from the training source seed.')
    data = load_dataset(args.data) if args.data else None
    if data is not None and dataset_fingerprint(data) != saved['dataset_sha256']:
        p.error('Dataset differs from checkpoint; classes must have exactly the same references.')
    condition = None
    if args.digit is not None:
        try:
            condition = condition_for_class(saved['labels'], args.digit)
        except ValueError as exc:
            p.error(str(exc))
    output=args.output_dir or args.checkpoint.parent/('test_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True,exist_ok=False)
    if data is not None:
        print(json.dumps(evaluate(model,renderer,data,output,args.particles,args.seed,args.sampling_steps),indent=2))
    else:
        sample=generate(model,renderer,None if condition is None else [condition]*args.trials,
                        args.particles,args.seed,args.trials,args.sampling_steps)
        sample['class_labels'] = saved['labels'].numpy()[sample['image_ids']]
        np.savez_compressed(output/'samples.npz',**sample)
        import matplotlib.pyplot as plt
        for i in range(len(sample['image_ids'])):
            fig=plot_generation(sample,saved['labels'],i)
            fig.savefig(output/f'generation_{i:03d}.png',dpi=160);plt.close(fig)
        (output/'metadata.json').write_text(json.dumps(dict(seed=sample['seed'],sampling_steps=args.sampling_steps,class_labels=sample['class_labels'].tolist()),indent=2))
        print(f'Saved fresh generations to {output}')


if __name__=='__main__':
    main()
