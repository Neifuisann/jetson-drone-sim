# gọi libngspice qua ctypes: run(mạch) -> dict véc-tơ
import ctypes as C,numpy as np,sys
L=C.CDLL('libngspice.so.0'); LOG=[]
PC=C.CFUNCTYPE(C.c_int,C.c_char_p,C.c_int,C.c_void_p); EX=C.CFUNCTYPE(C.c_int,C.c_int,C.c_bool,C.c_bool,C.c_int,C.c_void_p)
_p=PC(lambda s,i,u:LOG.append(s.decode(errors='replace')) or 0); _e=EX(lambda *a:0)
class VI(C.Structure): _fields_=[('n',C.c_char_p),('t',C.c_int),('f',C.c_short),('r',C.POINTER(C.c_double)),('c',C.POINTER(C.c_double)),('l',C.c_int)]
L.ngGet_Vec_Info.restype=C.POINTER(VI); L.ngSpice_CurPlot.restype=C.c_char_p; L.ngSpice_AllVecs.restype=C.POINTER(C.c_char_p); L.ngSpice_Init(_p,None,_e,None,None,None,None)
def run(txt,show=False):
    LOG.clear(); ls=[x.strip() for x in txt.strip().splitlines() if x.strip()]+['.end']; a=(C.c_char_p*(len(ls)+1))(*[x.encode() for x in ls],None); L.ngSpice_Command(b'destroy all'); L.ngSpice_Circ(a); L.ngSpice_Command(b'run'); p=L.ngSpice_CurPlot(); v=L.ngSpice_AllVecs(p); o={}; i=0
    while v[i]:
        q=L.ngGet_Vec_Info(p+b'.'+v[i]).contents; o[v[i].decode()]=np.array(q.r[:q.l]) if q.r else np.array(q.c[:2*q.l]).view(complex); i+=1
    if show or not o or not any(k in o for k in('time','frequency')): print('\n'.join(LOG[-25:]))
    return o
