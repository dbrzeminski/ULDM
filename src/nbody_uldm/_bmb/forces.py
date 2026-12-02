"""Average the longitudinal forces of a spherical assembly over incident waves."""

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation, localcontext
from numbers import Integral


def _decimal(value):
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Force response values must be finite real numbers") from exc
    if not result.is_finite():
        raise ValueError("Force response values must be finite real numbers")
    return result


def average_force_response(response, *, k0, quadrature, pressure=1, precision_digits=50):
    """Integrate named, signed force response channels along the boost.

    Supply a callable returning one mapping at each physical k in m^-1, or an
    iterable of mappings aligned with quadrature.wave_numbers(k0). Each channel
    must be supplied at every node. Force channels contain F_norm/k^2 and
    acceleration channels also include the division by inertial mass.
    Multiplication by pressure=rho_DM*v0^2 (in Pa) gives N and m/s^2 respectively.
    Unit pressure returns the corresponding coefficients per Pa.

    Quadrature weights already integrate the projected incident direction.
    Responses may be Decimal values or decimal strings. Computations use the
    selected decimal precision and return Decimal values.
    """
    if (isinstance(precision_digits, bool) or not isinstance(precision_digits, Integral)
            or precision_digits < 25):
        raise ValueError("precision_digits must be an integer >=25")
    pressure = _decimal(pressure)
    if pressure < 0:
        raise ValueError("pressure must be nonnegative")
    dipole = quadrature.weights.get(1)
    if dipole is None:
        raise ValueError("quadrature must include the L=1 weights")
    k = quadrature.wave_numbers(k0)
    rows = map(response, map(float, k)) if callable(response) else response
    sums = {}
    with localcontext() as ctx:
        ctx.prec = int(precision_digits)
        for y, weight, row in zip(quadrature.y, dipole, rows, strict=True):
            if not isinstance(row, Mapping) or not row or not all(isinstance(key, str) for key in row):
                raise ValueError("Each force response must map channel names to signed values")
            if not sums:
                sums = dict.fromkeys(row, Decimal(0))
            elif sums.keys() != row.keys():
                raise ValueError("Force response channels must be the same at every node")
            factor = _decimal(weight) * _decimal(y)**2
            for channel, value in row.items():
                sums[channel] += factor * _decimal(value)
        return {channel: pressure * value for channel, value in sums.items()}


def _longitudinal(result, name):
    return [_decimal(vector[2]) for vector in result.get(name + "_decimal", result[name])]


def four_layer_force_response(result):
    """Convert one solve_four_layer result to named longitudinal response channels.

    force_1 through force_4 and acceleration_1 through acceleration_4 follow
    layer order. The born_ counterparts include d^2. Q, Q_contour and Q_born
    are the inner-minus-outer acceleration responses. The contour force keys
    use zero-based indices into the solver's contour list. The test-mass contour
    accelerations use the first contour in each test gap.
    """
    inputs = result["input"]
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, result.get("dps", 50))
        k_squared = _decimal(inputs["k"])**2
        d_squared = _decimal(inputs["coupling"])**2
        masses = list(map(_decimal, result.get(
            "masses_kg_decimal", [layer["mass_kg"] for layer in inputs["layers"]]
        )))
        material = [value / k_squared for value in _longitudinal(result, "material_forces")]
        contours = [value / k_squared for value in _longitudinal(result, "contour_forces")]
        born = [d_squared * _decimal(value) / k_squared
                for value in result["born"]["formfactor_B"]]
        accelerations = [value / mass for value, mass in zip(material, masses, strict=True)]
        if "accelerations_over_k2_decimal" in result:
            accelerations[:2] = map(_decimal, result["accelerations_over_k2_decimal"])
        contour_accelerations = [contours[2] / masses[0],
                                 (contours[4] - contours[2]) / masses[1]]
        if "contour_accelerations_over_k2_decimal" in result:
            contour_accelerations = list(map(_decimal, result["contour_accelerations_over_k2_decimal"]))

        channels = {}
        for index, (force, acceleration, born_force, mass) in enumerate(
            zip(material, accelerations, born, masses, strict=True), start=1
        ):
            channels[f"force_{index}"] = force
            channels[f"acceleration_{index}"] = acceleration
            channels[f"born_force_{index}"] = born_force
            channels[f"born_acceleration_{index}"] = born_force / mass
        for index, force in enumerate(contours):
            channels[f"contour_force_{index}"] = force
        for index, acceleration in enumerate(contour_accelerations, start=1):
            channels[f"contour_acceleration_{index}"] = acceleration
        channels["transport_force"] = _decimal(
            result.get("transport_force_decimal", result["transport_force"])
        ) / k_squared
        channels["Q"] = _decimal(result.get(
            "Q_decimal", result.get("Q", result.get("differential_acceleration_scaled_modal",
                                                    accelerations[0] - accelerations[1]))
        ))
        channels["Q_contour"] = _decimal(result.get("Q_contour_decimal", result["Q_contour"]))
        channels["Q_born"] = _decimal(result["born"]["Q_born"])
        return channels


def concentric_force_response(result, *, k_m_inv, masses_kg=None):
    """Convert one solve_concentric result to longitudinal force responses.

    Supply the physical wave number k_m_inv in m^-1. The caller matches this
    to the length unit of the core--shell solver inputs. For acceleration,
    supply a mapping of 'core' and 'shell' to their inertial masses in kg.
    """
    physical_k = _decimal(k_m_inv)
    if physical_k <= 0:
        raise ValueError("k_m_inv must be positive")
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        k_squared = physical_k**2
        coupling_squared = _decimal(result["geometry"]["coupling"])**2
        channels = {f"force_{name}": _decimal(result["forces"][name][2]) / k_squared
                    for name in ("core", "shell", "total")}
        for name, vector in zip(("core", "shell"), result["born"]["body_coefficients"], strict=True):
            channels[f"born_force_{name}"] = coupling_squared * _decimal(vector[2]) / k_squared
        if masses_kg is not None:
            if masses_kg.keys() != {"core", "shell"}:
                raise ValueError("masses_kg must specify core and shell")
            for name, value in masses_kg.items():
                mass = _decimal(value)
                if mass <= 0:
                    raise ValueError("inertial masses must be positive")
                channels[f"acceleration_{name}"] = channels[f"force_{name}"] / mass
                channels[f"born_acceleration_{name}"] = channels[f"born_force_{name}"] / mass
            channels["Q"] = channels["acceleration_core"] - channels["acceleration_shell"]
            channels["Q_born"] = channels["born_acceleration_core"] - channels["born_acceleration_shell"]
        return channels
