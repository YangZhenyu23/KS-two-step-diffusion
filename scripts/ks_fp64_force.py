"""Fused FP64 evaluator of the same all-pairs drift as cloud_overnight.

Use the CUDA driver and NVRTC shipped alongside Windows PyTorch. The change
is limited to how the double precision pair forces are summed. No cutoff,
nearest-neighbor approximation, or single precision force evaluation.
"""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import math

import numpy as np
import torch


SOURCE = r"""
extern "C" __global__ void pairs(const double *xyz, double *out, int n,
                                int start, double delta2, double mult) {
    const int i = start + blockIdx.x;
    const int k = threadIdx.x;
    const double x = xyz[i], y = xyz[n+i], z = xyz[2*n+i];
    double ax = 0., ay = 0., az = 0.;
    for (int j=k; j<n; j+=128) {
        double dx = x-xyz[j], dy = y-xyz[n+j], dz = z-xyz[2*n+j];
        double d = dx*dx+dy*dy+dz*dz;
        double t = d+delta2;
        double f = (d>0.) ? (delta2-d)/((12.566370614359172*sqrt(d))*(t*t)) : 0.;
        ax += dx*f; ay += dy*f; az += dz*f;
    }
    __shared__ double partial[3][4];
    for (int l=16; l>0; l/=2) {
        ax += __shfl_down_sync(0xffffffff,ax,l);
        ay += __shfl_down_sync(0xffffffff,ay,l);
        az += __shfl_down_sync(0xffffffff,az,l);
    }
    if ((k&31)==0) {
        partial[0][k/32]=ax; partial[1][k/32]=ay; partial[2][k/32]=az;
    }
    __syncthreads();
    if (k<3) out[3*i+k]=mult*((partial[k][0]+partial[k][1])+
                              (partial[k][2]+partial[k][3]));
}
"""


def checked(status):
    if status != 0:
        raise RuntimeError(f"CUDA/NVRTC error {status}")


@lru_cache(None)
def compile_force():
    torch.cuda.init()
    lib = Path(torch.__file__).parent / "lib"
    dll = next(p for p in lib.glob("nvrtc64_*.dll") if ".alt." not in p.name)
    nv, driver = C.CDLL(str(dll)), C.WinDLL("nvcuda.dll")
    ptr, ref = C.c_void_p, C.byref
    prog, module, kernel = ptr(), ptr(), ptr()
    checked(nv.nvrtcCreateProgram(ref(prog), SOURCE.encode(), b"pairs.cu", 0, None, None))
    major, minor = torch.cuda.get_device_capability()
    flags = (C.c_char_p*2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"--fmad=false")
    status = nv.nvrtcCompileProgram(prog, 2, flags)
    nbytes = C.c_size_t()
    if status:
        nv.nvrtcGetProgramLogSize(prog,ref(nbytes))
        msg = C.create_string_buffer(nbytes.value)
        nv.nvrtcGetProgramLog(prog,msg)
        raise RuntimeError(msg.value.decode())
    checked(nv.nvrtcGetCUBINSize(prog,ref(nbytes)))
    binary = C.create_string_buffer(nbytes.value)
    checked(nv.nvrtcGetCUBIN(prog,binary))
    checked(nv.nvrtcDestroyProgram(ref(prog)))
    checked(driver.cuModuleLoadData(ref(module),binary))
    checked(driver.cuModuleGetFunction(ref(kernel),module,b"pairs"))
    return driver, module, kernel


def force(points, chi, delta=0.1):
    assert points.is_cuda and points.dtype == torch.float64 and points.ndim==2
    n = len(points)
    assert points.shape == (n,3) and 0 < n <= 1000000
    driver, module, kernel = compile_force()
    xyz = points.T.contiguous()
    out = torch.empty((n,3), dtype=points.dtype, device=points.device)
    start = C.c_int(0)
    args = [C.c_void_p(xyz.data_ptr()), C.c_void_p(out.data_ptr()), C.c_int(n),
            start, C.c_double(delta**2), C.c_double(-chi/n)]
    params = (C.c_void_p*len(args))(*[C.addressof(a) for a in args])
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    # Limit launch duration on display GPUs.
    for j in range(0,n,2048):
        start.value = j
        checked(driver.cuLaunchKernel(kernel, min(n-j,2048),1,1,128,1,1,0,stream,params,None))
    return out


@torch.no_grad()
def simulate(initial, sigma, mu, noises, chi=16*math.pi, dt=None):
    dt = 0.02/len(noises) if dt is None else dt
    points = torch.as_tensor(initial,device="cuda",dtype=torch.float64).clone()
    for noise in noises:
        points[:,0] += dt*float(sigma)*torch.exp(-points[:,1].square()-points[:,2].square())
        inc = torch.as_tensor(noise,device="cuda",dtype=torch.float64)
        points = points + dt*force(points,chi) + math.sqrt(2*mu*dt)*inc
        if not torch.isfinite(points).all():
            raise FloatingPointError("Non-finite trajectory")
    return points.cpu().numpy().astype(np.float32)
