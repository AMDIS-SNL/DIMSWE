"""The cfg entry of a pointwise network of a metric bracket (``threewaymetric.networks.mobility``,
``thermoviscousmetric.networks.transport``). Pure Python: neither JAX nor Firedrake is needed to check a configuration."""
import dataclasses

#: 'residual': a positive factor exp(N), which starts at 1 (zero last layer); 'rates': the free positive factor softplus(N)
NETWORK_MODES = ('residual', 'rates')


@dataclasses.dataclass(frozen=True)
class PointwiseNetworkConfig:
    """Mode, architecture and weights of a network with positive factors as outputs.

    Attributes:
        mode: 'residual' (factor exp(N), starts at the analytic coefficients) or 'rates' (factor softplus(N)).
        hidden: hidden-layer widths.
        activation: MLP activation.
        seed: seed of the weight initialization (when weights_file is None).
        weights_file: .npz written by dimswe.ml.networks.save_params, or None.
    """

    mode: str = 'residual'
    hidden: tuple = (16, 16)
    activation: str = 'tanh'
    seed: int = 0
    weights_file: str = None


def parse_network_config(section, name, networks, config_class=PointwiseNetworkConfig):
    """Parse a bracket's ``networks`` entry, which may hold one network.

    Args:
        section: the bracket's cfg block name, for the messages.
        name: the network's name.
        networks: the value of ``networks`` (``{name: {...}}``, or empty).
        config_class: PointwiseNetworkConfig or a subclass with further entries.

    Returns:
        an instance of config_class, or None without a network.

    Raises:
        ValueError: not a mapping, unknown entries, or a value out of range.
    """
    where = section + '.networks'
    networks = networks or {}
    if not isinstance(networks, dict):
        raise ValueError(where + ' must be a mapping, got ' + repr(networks))
    unknown = sorted(set(networks) - {name})
    if unknown:
        raise ValueError(where + ' has unknown entries ' + str(unknown) + '; allowed: ' + str([name]))
    block = networks.get(name)
    if block is None:
        return None
    where += '.' + name
    if not isinstance(block, dict):
        raise ValueError(where + ' must be a mapping, got ' + repr(block))
    block = dict(block)
    allowed = [field.name for field in dataclasses.fields(config_class)]
    unknown = sorted(set(block) - set(allowed))
    if unknown:
        raise ValueError('unknown ' + where + ' keys ' + str(unknown) + '; allowed: ' + str(allowed))
    if block.get('mode', 'residual') not in NETWORK_MODES:
        raise ValueError(where + '.mode must be residual or rates, got ' + repr(block['mode']))
    if 'hidden' in block:
        block['hidden'] = tuple(int(width) for width in block['hidden'])
        if not block['hidden'] or min(block['hidden']) < 1:
            raise ValueError(where + '.hidden must be a nonempty list of positive widths')
    if 'seed' in block:
        block['seed'] = int(block['seed'])
    return config_class(**block)
