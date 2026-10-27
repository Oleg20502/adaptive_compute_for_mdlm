"""Inference-only interpreter; never executes generated programs."""
import sys
from ..io import read_json
from .runtime import benchmark_worker, sample_worker

if __name__ == '__main__':
    request=read_json(sys.argv[1])
    if request['operation']=='benchmark':benchmark_worker(request)
    elif request['operation']=='sample':sample_worker(request)
    else:raise ValueError('Unknown routed operation')
