"""Multi-layer perceptron implemented in Equinox."""

import equinox as eqx
import jax
from jaxtyping import Array, PRNGKeyArray


class MLP(eqx.Module):
    """Multi-layer perceptron with configurable activation."""

    layers: list
    activation: callable = eqx.field(static=True)
    _final_activation: bool = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKeyArray,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_hidden_layers: int = 2,
        activation=jax.nn.tanh,
        final_activation: bool = False,
        final_layer_init_std: float = None,
    ):
        """Initialize MLP.

        Args:
            key: PRNG key
            input_dim: Input dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension
            num_hidden_layers: Number of hidden layers
            activation: Activation function
            final_activation: Apply activation after the final layer
            final_layer_init_std: If set, draw final layer weights and bias from
                N(0, std^2) instead of the eqx.nn.Linear default.
        """
        self.activation = activation
        self._final_activation = final_activation

        self.layers = []

        keys = jax.random.split(key, num_hidden_layers + 1)

        # Hidden layers (none when num_hidden_layers == 0: a single linear map).
        prev_dim = input_dim
        for i in range(num_hidden_layers):
            self.layers.append(eqx.nn.Linear(prev_dim, hidden_dim, key=keys[i]))
            prev_dim = hidden_dim

        if final_layer_init_std is not None:
            key_w, key_b = jax.random.split(keys[-1])
            weight = jax.random.normal(key_w, (output_dim, prev_dim)) * final_layer_init_std
            bias = jax.random.normal(key_b, (output_dim,)) * final_layer_init_std
            final_layer = eqx.nn.Linear(prev_dim, output_dim, key=keys[-1])
            final_layer = eqx.tree_at(
                lambda layer: (layer.weight, layer.bias),
                final_layer,
                (weight, bias)
            )
            self.layers.append(final_layer)
        else:
            self.layers.append(eqx.nn.Linear(prev_dim, output_dim, key=keys[-1]))

    def __call__(self, x: Array) -> Array:
        for layer in self.layers[:-1]:
            x = layer(x)
            x = self.activation(x)

        x = self.layers[-1](x)

        if self._final_activation:
            x = self.activation(x)

        return x
