import sys,os,time
sys.path.insert(0,os.path.expanduser('~/w'))
from kiboengine.swarm import Swarm
import numpy as np
r=os.path.expanduser('~/mnt/KiboEngine/models/gpt-oss-%sb'%sys.argv[1]); ids=[int(x) for x in open('ids').read().split()]
with Swarm(r,context=512,cache_mib=int(sys.argv[3]),threads=4,reserve_mib=300) as m:
    print('listo',flush=True)
    for t in ids: x=m.run([t])
    print("entrada leida",flush=True); out=[]
    for _ in range(int(sys.argv[2])):
        z=np.ascontiguousarray(x[0],np.float32); b=m.output.best(z)
        w=m.output.original([b]); y=np.empty(1,np.float32); m.lib.kibo_bf16(z.ctypes.data,1,w.ctypes.data,1,m.h,0,1,y.ctypes.data)
        print(b,'%.9g'%y[0],flush=True); out.append(b); x=m.run([b])
