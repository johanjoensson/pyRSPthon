"""
Lossless reading and editing of the basis/core parts of RSPt's data and
dataForm files.
"""

from .datafile import Basis, CoreState, DataFile, DataFileError, Tail, TypeBlock

__all__ = ["Basis", "CoreState", "DataFile", "DataFileError", "Tail", "TypeBlock"]
