"""Neural network models and transformations."""

# Order matters: deep_sets and ferminet_vector_field import from this partially
# initialized package, so MLP and the ferminet names must be bound first.
from vmc.models.mlp import MLP
from vmc.models.deep_sets import DeepSets, PairwiseDeepSets, PairwiseDeepSetsGradient
from vmc.models.cnf import CNF
from vmc.models.ferminet import FermiNetLayer, ferminet_input_features
from vmc.models.ferminet_vector_field import FermiNetVectorField

__all__ = [
    "MLP",
    "DeepSets",
    "PairwiseDeepSets",
    "PairwiseDeepSetsGradient",
    "CNF",
    "FermiNetLayer",
    "ferminet_input_features",
    "FermiNetVectorField",
]
