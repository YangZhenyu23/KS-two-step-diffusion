from dataclasses import asdict, dataclass, field
import numpy as np

A_MIN, A_MAX = .25, 4.0


@dataclass
class Config:
    case: str = "ou"
    kill: bool = False
    profile: str = "full"
    seed: int = 0
    device: str = "auto"
    threads: int = 4
    train_a: list = field(default_factory=lambda: np.geomspace(A_MIN, A_MAX, 8).tolist())
    validation_a: list = field(default_factory=lambda: [.32, .73, 1.65, 3.45])
    interpolation_a: list = field(default_factory=lambda: np.sqrt(
        np.geomspace(A_MIN, A_MAX, 8)[:-1] * np.geomspace(A_MIN, A_MAX, 8)[1:]).round(14).tolist())
    extrapolation_a: list = field(default_factory=lambda: [.2, 4.5, 5.])
    D: float = .2
    theta: float = np.pi / 4
    condition_min: float = A_MIN
    condition_max: float = A_MAX
    train_n: int = 50000
    validation_n: int = 20000
    eval_n: int = 100000
    replicates: int = 3
    width: int = 64
    mf_depth: int = 5
    dp_depth: int = 4
    condition_width: int = 16
    mf_updates_per_a: int = 2000
    ft_updates_per_a: int = 125
    dp_updates_per_a: int = 500
    mf_batch: int = 4096
    ft_batch: int = 2048
    dp_batch: int = 2048
    pair_chunk: int = 512
    pair_refresh: int = 4000
    validation_every: int = 1000
    checkpoint_every: int = 1000
    mf_lr: float = 1e-3
    mf_lr_end: float = 1e-4
    ft_lr: float = 1e-4
    ft_lr_end: float = 3e-5
    dp_lr: float = 1e-4
    weight_decay: float = 1e-5
    endpoint_weight: float = 1.
    adaptive_power: float = 0.
    dp_scale: float = .1
    displacement_weight: float = 1e-3
    dp_objective: str = "sinkhorn"
    sinkhorn_epsilon: float = .01
    sinkhorn_tolerance: float = 1e-5
    sinkhorn_initial_iters: int = 100
    sinkhorn_max_iters: int = 6400
    hist_bins: int = 96
    hist_halfwidth: float = 5.
    sliced_directions: int = 256
    mesh_sizes: list = field(default_factory=lambda: [128, 256, 512])
    truth_box: list = field(default_factory=lambda: [3.6, 5.5])
    mesh_tolerance: float = .01
    domain_tolerance: float = .005
    qsd_mesh: int = 160
    basis_grid: int = 9
    basis_width: float = .5
    basis_cutoff: float = 1e-8
    representatives: list = field(default_factory=lambda: [A_MIN, A_MAX, 1., 5.])
    convergence_n: list = field(default_factory=lambda: [1000, 5000, 20000, 100000, 200000])
    physical_n: int = 4000
    physical_dt: float = .005
    physical_horizon_rates: float = 5.
    diagnostics: bool = False  # Retained for compatibility with historical configs.
    require_truth_convergence: bool = True

    @classmethod
    def preset(cls, profile, **kw):
        cfg = cls(profile=profile, **kw)
        if profile == "quick":
            cfg.train_n, cfg.validation_n, cfg.eval_n = 2048, 1024, 2048
            cfg.replicates = 1
            cfg.mf_updates_per_a, cfg.ft_updates_per_a, cfg.dp_updates_per_a = 100, 10, 25
            cfg.mf_batch, cfg.ft_batch, cfg.dp_batch = 256, 128, 128
            cfg.pair_chunk, cfg.validation_every, cfg.checkpoint_every = 128, 200, 200
            cfg.hist_bins, cfg.sliced_directions = 32, 32
            cfg.mesh_sizes = [32, 64, 128]
            cfg.qsd_mesh = 88
            cfg.convergence_n = [256, 1024, 2048]
            cfg.physical_n, cfg.physical_horizon_rates = 512, 3.
            cfg.require_truth_convergence = False
        elif profile == "smoke":
            cfg.train_a, cfg.validation_a = [A_MIN, A_MAX], [.73]
            cfg.interpolation_a, cfg.extrapolation_a = [1.], [5.]
            cfg.train_n, cfg.validation_n, cfg.eval_n = 128, 128, 256
            cfg.replicates = 1
            cfg.width, cfg.mf_depth, cfg.dp_depth = 16, 2, 2
            cfg.mf_updates_per_a, cfg.ft_updates_per_a, cfg.dp_updates_per_a = 4, 2, 4
            cfg.mf_batch, cfg.ft_batch, cfg.dp_batch = 32, 32, 32
            cfg.pair_chunk, cfg.pair_refresh = 32, 4
            cfg.validation_every, cfg.checkpoint_every = 4, 4
            cfg.hist_bins, cfg.sliced_directions = 12, 8
            cfg.mesh_sizes = [20, 32]
            cfg.qsd_mesh = 48
            cfg.basis_grid = 5
            cfg.convergence_n = [64, 128, 256]
            cfg.physical_n, cfg.physical_horizon_rates = 128, 1.
            cfg.physical_dt = .02
            cfg.require_truth_convergence = False
        elif profile != "full":
            raise ValueError(f"Unknown profile {profile}")
        return cfg

    def validate(self):
        if self.case not in {"ou", "doublewell"}:
            raise ValueError("case must be ou or doublewell")
        if self.D != .2 or self.theta != np.pi / 4:
            raise ValueError("This project fixes D=0.2 and theta=pi/4.")
        if self.condition_min != A_MIN or self.condition_max != A_MAX:
            raise ValueError("The conditioning transform is fixed at [0.25, 4].")
        groups = [self.train_a, self.validation_a, self.interpolation_a, self.extrapolation_a]
        values = [float(a) for g in groups for a in g]
        if any(not g for g in groups) or min(values) <= 0 or len(set(values)) != len(values):
            raise ValueError("Parameter splits must be nonempty, positive and disjoint.")
        for name in ("train_n", "validation_n", "eval_n", "replicates", "width", "mf_depth",
                     "dp_depth", "mf_updates_per_a", "dp_updates_per_a", "mf_batch", "ft_batch",
                     "dp_batch", "pair_chunk", "pair_refresh", "validation_every", "checkpoint_every",
                     "hist_bins", "threads", "sliced_directions"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.ft_updates_per_a < 0 or self.dp_objective not in {"sinkhorn", "emd"}:
            raise ValueError("Invalid fine-tuning budget or DP objective")
        if self.sinkhorn_max_iters < self.sinkhorn_initial_iters:
            raise ValueError("Sinkhorn maximum budget is too small")
        if self.qsd_mesh < 16:
            raise ValueError("qsd_mesh must be at least 16")
        if len(self.mesh_sizes) < 2 or any(n < 8 for n in self.mesh_sizes):
            raise ValueError("Need at least two meshes with at least 8 cells per axis")
        if sorted(set(self.mesh_sizes)) != self.mesh_sizes:
            raise ValueError("mesh_sizes must be strictly increasing")
        if self.endpoint_weight < 0 or not 0 <= self.adaptive_power <= 1:
            raise ValueError("Invalid endpoint/adaptive weight")

    def to_dict(self):
        return asdict(self)

    def conditions(self, validation=True):
        groups = [("train", self.train_a), ("interpolation", self.interpolation_a),
                  ("extrapolation", self.extrapolation_a)]
        if validation:
            groups += [("validation", self.validation_a)]
        return [(split, float(a)) for split, vals in groups for a in vals]
