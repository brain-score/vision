"""
Helpers for code that must give the same result on xarray 2022.3.0 and on a later xarray.

On xarray 2022.3.0 the levels of a MultiIndex are not coordinates of their own; on a later xarray each level is a
coordinate and a key of `indexes`. A caller keeps its call of xarray 2022.3.0 and takes the later form only where
`levels_are_coordinates` is true.
"""
import pandas as pd


def _multi_index_levels(assembly):
    """The level names of each dimension that has a MultiIndex, in level order."""
    return {dim: list(assembly.indexes[dim].names) for dim in assembly.dims
            if dim in assembly.indexes and isinstance(assembly.indexes[dim], pd.MultiIndex)}


def levels_are_coordinates(assembly):
    """True where the MultiIndex levels of `assembly` are coordinates of their own, as on later xarray."""
    return any(level in assembly.coords for levels in _multi_index_levels(assembly).values() for level in levels)


def plain_coords(assembly, without=()):
    """
    The coordinates of `assembly` for the constructor of a new assembly, without the dimensions `without` and each
    coordinate on them. A MultiIndex gives its levels, in level order, at the place of its dimension coordinate, as
    plain values on that dimension: the constructor of the assembly builds the index again.
    """
    multi = _multi_index_levels(assembly)
    levels = {level for names in multi.values() for level in names}
    coords = {}
    for name, coord in assembly.coords.items():
        if name in without or set(coord.dims) & set(without) or name in levels:
            continue
        if name in multi:
            index = assembly.indexes[name]
            coords.update({level: (name, index.get_level_values(level).values) for level in multi[name]})
        else:
            coords[name] = (coord.dims, coord.values, coord.attrs)
    return coords
