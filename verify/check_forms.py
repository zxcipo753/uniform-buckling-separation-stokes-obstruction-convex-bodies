"""Algebra for the index, plate, reflection and averaged comparisons.

Exact: pressure energy signs, flat reflection equations, Fourier-mode
factorization and dilation. Numerical (55 digits): phase integrals in
tangential dimensions 1--9. Illustrations: finite inertia blocks, one
partition and interval trial, sampled axis, projection and rotation identities,
and polynomial no-slip box fields in dimensions 3--9. These do not prove
compactness, shell coercivity, projection loss or spectral bounds.
"""

from itertools import combinations

import mpmath as mp
import sympy as sp


def zero(expression):
    assert sp.simplify(expression) == 0, expression


def negative_index(matrix):
    return sum(count for value, count in matrix.eigenvals().items() if value < 0)


def check_inertia():
    for radical, nullity in ((0, 1), (1, 0), (2, 2)):
        cross = sp.diag(*range(1, nullity + 1))
        hyperbolic = sp.zeros(nullity).row_join(sp.eye(nullity)).col_join(
            sp.eye(nullity).row_join(cross))
        change = sp.eye(nullity).row_join(-cross / 2).col_join(
            sp.zeros(nullity).row_join(sp.eye(nullity)))
        exchange = sp.zeros(nullity).row_join(sp.eye(nullity)).col_join(
            sp.eye(nullity).row_join(sp.zeros(nullity)))
        assert change.T * hyperbolic * change == exchange
        form = sp.diag(-3, 7, hyperbolic, -2, 5, sp.zeros(radical + 1))
        subspace = sp.eye(form.rows)[:, :2 + nullity].row_join(
            sp.eye(form.rows)[:, form.rows - radical:])
        restriction = subspace.T * form * subspace
        complement = sp.Matrix.hstack(*(subspace.T * form).nullspace())
        intersection = subspace.cols - (form * subspace).rank()
        assert intersection == radical
        nonpositive = negative_index(restriction) + restriction.cols - restriction.rank()
        assert negative_index(form) - nonpositive == (
            negative_index(complement.T * form * complement) - intersection)
    energy, wave, harmonic, overlap, potential = sp.symbols("t W H C P", real=True)
    gradient = energy * (wave - overlap)
    mass = wave + harmonic - 2 * overlap
    zero(gradient - energy * mass - energy * (overlap - harmonic))
    flux = gradient + potential - energy * wave
    zero(flux - potential + energy * harmonic + gradient - energy * mass)
    zero(flux - potential - (gradient - energy * wave))


def check_flat_reflection():
    tangent, normal = sp.symbols("a r", positive=True)
    phase = -(tangent - sp.I * normal) / (tangent + sp.I * normal)
    pressure = tangent * (1 + phase)
    extension = -(1 + phase)
    zero(sp.I * normal * (phase - 1) - tangent * extension)
    zero(normal * (1 - phase) + sp.I * pressure)
    zero(tangent * (1 + phase) - pressure)
    zero(phase * sp.conjugate(phase) - 1)
    zero(sp.Matrix([tangent, -normal]).dot(sp.Matrix([normal, tangent])))
    zero(sp.Matrix([tangent, normal]).dot(sp.Matrix([-normal, tangent])))
    zero(sp.Matrix([sp.I * tangent, -tangent]).dot(sp.Matrix([sp.I, -1])))
    mp.mp.dps = 55
    for size in range(1, 10):
        integral = mp.quad(lambda radial: size * radial ** (size - 1) * mp.acos(radial), [0, 1])
        assert mp.almosteq(integral, mp.beta(mp.mpf(size + 1) / 2, mp.mpf(1) / 2) / 2)
        volume = mp.pi ** (mp.mpf(size) / 2) / mp.gamma(1 + mp.mpf(size) / 2)
        area = 2 * mp.pi ** (mp.mpf(size + 1) / 2) / mp.gamma(mp.mpf(size + 1) / 2)
        assert mp.almosteq(area * integral, volume * mp.pi)


def check_periodic_shell():
    frequency, level, eigen, ratio = sp.symbols("x E L a", positive=True)
    diagonal = eigen ** 2 + (2 * frequency - level) * eigen + frequency * (frequency - level)
    zero(diagonal - (eigen + frequency) * (eigen + frequency - level))
    zero(diagonal.subs(frequency, level - eigen))
    dimension = sp.symbols("n", integer=True, positive=True)
    scaled = (eigen ** 2 * ratio ** (dimension - 4)
              + (2 * frequency - level) * eigen * ratio ** (dimension - 2)
              + frequency * (frequency - level) * ratio ** dimension)
    zero(scaled - ratio ** dimension * diagonal.subs(eigen, eigen / ratio ** 2))
    parameter = sp.symbols("s", real=True)
    function = 1 + parameter + parameter ** 3
    partition = [sp.sin(parameter), sp.cos(parameter)]
    zero(sp.trigsimp(sum((weight * function).diff(parameter) ** 2 for weight in partition)
                     - function.diff(parameter) ** 2 - function ** 2))
    for base_dim in (1, 2, 3, 7):
        for transverse_dim in (1, 3, 5):
            axes = [sp.Integer(100) ** index for index in range(base_dim, 0, -1)]
            scale = sp.Integer(7)
            dimension = base_dim + transverse_dim
            zero(sp.prod(value / scale for value in axes) * scale ** (dimension - 1)
                 - sp.prod(axes) * scale ** (transverse_dim - 1))
    coordinate = sp.symbols("y", real=True)
    interval_trial = sp.sin(coordinate) ** 2
    mass, energy, bending = [sp.integrate(interval_trial.diff(coordinate, order) ** 2,
                                         (coordinate, 0, sp.pi)) for order in (0, 1, 2)]
    zero(bending - 4 * energy)
    assert energy > mass
    for squared in (sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(3, 4)):
        assert bending + (2 * squared - 2) * energy + squared * (squared - 2) * mass > 0
        assert diagonal.subs({level: 2, eigen: 1, frequency: squared}) < 0


def check_projection_and_curls():
    for dimension in range(2, 10):
        momentum = sp.Matrix(range(1, dimension + 1))
        vector = sp.Matrix([index - 1 + sp.I * (index + 3) for index in range(dimension)])
        squared = momentum.dot(momentum)
        projection = sp.eye(dimension) - momentum * momentum.T / squared
        assert projection ** 2 == projection and projection.trace() == dimension - 1
        exterior = 0
        rotations = sp.zeros(dimension)
        for first, second in combinations(range(dimension), 2):
            rotation = sp.zeros(dimension)
            rotation[first, second], rotation[second, first] = 1, -1
            zero(momentum.dot(rotation * momentum))
            rotations += rotation.T * rotation
            exterior += sp.Abs(momentum.dot(rotation * vector)) ** 2
        assert rotations == (dimension - 1) * sp.eye(dimension)
        zero(exterior / squared - (vector.H * projection * vector)[0])
        radial = sp.symbols("r", positive=True)
        derivative = radial ** (1 - dimension)
        zero(derivative.diff(radial) + (dimension - 1) * derivative / radial)
        assert derivative.diff(radial).is_negative
        fourier = sp.symbols("z", real=True)
        zero(sp.integrate((1 - fourier ** 2) * dimension * fourier ** (dimension - 1),
                          (fourier, 0, 1)) * (1 + sp.Rational(dimension, 2)) - 1)


def check_box_fields():
    height = sp.symbols("y", real=True)
    for dimension in range(3, 10):
        base = sp.symbols(f"x0:{dimension - 1}", real=True)
        potential = sp.prod(axis ** 2 * (1 - axis) ** 2 for axis in base)
        field = sp.zeros(dimension, 1)
        field[0] = potential.diff(base[1]) * sp.sin(height)
        field[1] = -potential.diff(base[0]) * sp.sin(height)
        assert field[0].subs(dict.fromkeys(base, sp.Rational(1, 3))).subs(height, sp.pi / 2) > 0
        zero(sum(component.diff(axis) for component, axis in zip(field, (*base, height))))
        for axis in base:
            assert field.subs(axis, 0) == field.subs(axis, 1) == sp.zeros(dimension, 1)
        assert field.subs(height, 0) == field.subs(height, sp.pi) == sp.zeros(dimension, 1)
        for component in field:
            zero(component.diff(height, 2) + component)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE; checks require assertions.")
    check_inertia()
    check_flat_reflection()
    check_periodic_shell()
    check_projection_and_curls()
    check_box_fields()
    print("PASS: form and reflection algebra; phase quadrature; finite models and no-slip fields")
