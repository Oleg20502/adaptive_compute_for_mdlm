"""Disposable encoder interpreter keeps attention/model imports isolated."""
import sys
from ..io import read_json
from .features import cache_one

if __name__ == '__main__':
    request=read_json(sys.argv[1])
    print(cache_one(request['cfg'],request['output'],request['kind'],request['parts'],request['identity']))
