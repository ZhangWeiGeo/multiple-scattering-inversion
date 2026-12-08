"""
fd_stencils -- coefficient design of explicit and implicit FD stencils.

Copies of Check_func/FD_stencils/implicit_fd.py and explicit_fd_opt.py (keep them in sync);
the only change is the package-relative import in explicit_fd_opt.py.
"""
from . import implicit_fd, explicit_fd_opt   # noqa: F401
