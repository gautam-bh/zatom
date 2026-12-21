"""`mattergen-generate` with a custom number-of-atoms distribution.

MatterGen's CLI always samples cell sizes from its built-in ALEX_MP_20 distribution (<= 20
atoms). To compare with Zatom at matbench sizes (median 20, up to 444 atoms), this wrapper
registers a distribution from a JSON file ({"<n_atoms>": probability, ...}) and makes it the
default, then runs the unchanged CLI. All other arguments pass through to `mattergen-generate`.

Usage:
    MG_NUM_ATOMS_JSON=matbench_num_atoms.json python mattergen_generate_sized.py <mattergen-generate args>

Note: MatterGen was trained on cells of <= 20 atoms, so larger sizes are out of distribution for it.
"""

import functools
import json
import os
import sys

import mattergen.generator as generator
from mattergen.common.data.num_atoms_distribution import NUM_ATOMS_DISTRIBUTIONS
from mattergen.scripts.generate import _main

path = os.environ["MG_NUM_ATOMS_JSON"]
name = os.path.splitext(os.path.basename(path))[0].upper()
with open(path) as f:
    NUM_ATOMS_DISTRIBUTIONS[name] = {int(n): float(p) for n, p in json.load(f).items()}

_init = generator.CrystalGenerator.__init__


@functools.wraps(_init)
def _init_with_distribution(self, *args, **kwargs):
    kwargs.setdefault("num_atoms_distribution", name)
    _init(self, *args, **kwargs)


generator.CrystalGenerator.__init__ = _init_with_distribution
print(f"num_atoms_distribution: {name} from {path}", file=sys.stderr)
sys.exit(_main())
