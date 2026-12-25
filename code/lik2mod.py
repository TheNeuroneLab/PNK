import ctypes,os,numpy as np
_K=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),"lik2.dylib")).lik2; _K.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5+[ctypes.c_double]*4+[ctypes.c_void_p]; _K.restype=None
def run(Y,ok,post,a,Q,pi0,dl,s2,nu):
    c=lambda z,t=float:np.ascontiguousarray(z,t); Y,o,p,a,Q=c(Y),c(ok,np.uint8),c(post,np.uint8),c(a),c(Q); L=np.zeros(Y.shape[0]); _K(*Y.shape,*(z.ctypes.data for z in (Y,o,p,a,Q)),pi0,dl,s2,nu,L.ctypes.data); return L
