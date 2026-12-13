"""ctypes bindings for kernel/qkernels.c."""
import ctypes
import pathlib
import numpy as np

_dir = pathlib.Path(__file__).resolve().parent.parent / "kernel"
_path = next((p for p in (_dir / "libqkernels.so", _dir / "libqkernels.dylib") if p.exists()), None)
if _path is None:
    raise ImportError("kernel library not built: run `make kernel`")
_lib = ctypes.CDLL(str(_path))
_p = ctypes.c_void_p
_i = ctypes.c_int
_lib.conv3x3_f32.argtypes = [_p, _i, _i, _i, _i, _p, _p, _i, _i, _p, _i]
_lib.conv3x3_q.argtypes = [_p, _i, _i, _i, _i, _p, _p, _p, _p, _i, _i, _p, _i]
_lib.qk_have_avx2.restype = _i
_lib.qk_have_vnni.restype = _i

MODES = {0: "plain C", 1: "AVX2", 2: "AVX-512"}


def have_avx2():
    return bool(_lib.qk_have_avx2())


def have_vnni():
    return bool(_lib.qk_have_vnni())


def aligned(a, dtype=None, boundary=64):
    """A copy of `a` whose data starts on a 64-byte boundary.

    numpy gives no such guarantee, and where an array happens to start
    changed the float kernels' speed by up to 2x from one process to the
    next. Benchmarks and the kernels' outputs use aligned arrays.
    """
    a = np.asarray(a, dtype)
    buf = np.empty(a.nbytes + boundary, np.uint8)
    off = (-buf.ctypes.data) % boundary
    out = buf[off:off + a.nbytes].view(a.dtype).reshape(a.shape)
    out[...] = a
    return out


def _ptr(a):
    return a.ctypes.data_as(_p)


def conv_f32(x, w, b, mode, relu=True):
    x = np.ascontiguousarray(x, np.float32)
    w = np.ascontiguousarray(w, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    n, h, wd, ic = x.shape
    y = aligned(np.empty((n, h, wd, w.shape[0]), np.float32))
    _lib.conv3x3_f32(_ptr(x), n, h, wd, ic, _ptr(w), _ptr(b), w.shape[0], int(relu), _ptr(y), mode)
    return y


def conv_q(x, w, b, mult, shift, qmax, mode):
    x = np.ascontiguousarray(x, np.uint8)
    w = np.ascontiguousarray(w, np.int8)
    b = np.ascontiguousarray(b, np.int32)
    mult = np.ascontiguousarray(mult, np.int32)
    shift = np.ascontiguousarray(shift, np.int32)
    n, h, wd, ic = x.shape
    y = aligned(np.empty((n, h, wd, w.shape[0]), np.uint8))
    _lib.conv3x3_q(_ptr(x), n, h, wd, ic, _ptr(w), _ptr(b), _ptr(mult), _ptr(shift), w.shape[0], qmax, _ptr(y), mode)
    return y
