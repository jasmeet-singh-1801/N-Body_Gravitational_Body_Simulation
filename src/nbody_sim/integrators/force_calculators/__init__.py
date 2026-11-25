from . import vectorized
from . import loop_based
from . import p3m

try:
    from . import numba_jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

__all__ = ['vectorized', 'loop_based', 'p3m']
if NUMBA_AVAILABLE:
    __all__.append('numba_jit')
