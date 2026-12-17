"""Local algebra and finite models for plates, packets and Riesz means.

Exact: coupled Fourier-pair energy, dyadic rescaling and selected geometric
sums. Numerical (50 digits): discrete Fourier grids, flat flux samples and
one-period quadratures. Lattice ties, a matrix expansion and Riesz duality
are finite examples, not proofs of limiting counts, graph synthesis,
reverse Fatou, or infinite-dimensional trace-norm bounds.
"""

from itertools import product

import mpmath as mp
import sympy as sp


def check_plate():
    momentum, level = sp.symbols("p t", positive=True)
    vertical, first, second = sp.symbols("v v1 v2", real=True)
    horizontal = sp.I * first / momentum
    horizontal_prime = sp.I * second / momentum
    assert sp.simplify(sp.I * momentum * horizontal + first) == 0
    mass = sp.Abs(horizontal) ** 2 + vertical ** 2
    gradient = sp.Abs(horizontal_prime) ** 2 + first ** 2 + momentum ** 2 * mass
    model = (second ** 2 + (2 * momentum ** 2 - level) * first ** 2
             + momentum ** 2 * (momentum ** 2 - level) * vertical ** 2)
    assert sp.simplify(momentum ** 2 * (gradient - level * mass) - model) == 0
    assert sp.simplify(momentum ** 2 * (momentum ** 2 - 2) + 1 - (momentum ** 2 - 1) ** 2) == 0
    for dimension in (2, 3, 4):
        radius = 6
        full = sum(sum(value ** 2 for value in point) <= radius ** 2
                   for point in product(range(-radius, radius + 1), repeat=dimension))
        positive = sum(sum(value ** 2 for value in point) < radius ** 2
                       for point in product(range(1, radius + 1), repeat=dimension))
        axes = sum(sum(value ** 2 for value in point) <= radius ** 2 and 0 in point
                   for point in product(range(-radius, radius + 1), repeat=dimension))
        ties = sum(sum(value ** 2 for value in point) == radius ** 2 and 0 not in point
                   for point in product(range(-radius, radius + 1), repeat=dimension))
        assert full == 2 ** dimension * positive + axes + ties
        base, index = sp.symbols("c k", positive=True)
        scalar = base * (index / ((dimension - 1) * base))
        assert sp.simplify(dimension * scalar - index - index / (dimension - 1)) == 0


def check_packet_frame():
    mp.mp.dps = 50
    for dimension in range(1, 5):
        grid = list(product(range(3), repeat=dimension))
        coefficients = [mp.mpc(index % 13 - 1, index % 7 + 2) for index in range(len(grid))]
        phase = mp.exp(2 * mp.pi * mp.j / 3)
        powers = [phase ** exponent for exponent in range(3)]
        total = 0
        for point in grid:
            amplitude = sum(value * powers[sum(left * right for left, right in zip(point, mode)) % 3]
                            for value, mode in zip(coefficients, grid))
            total += abs(amplitude) ** 2
        assert abs(total / len(grid) - sum(abs(value) ** 2 for value in coefficients)) < mp.mpf("1e-40")
        tangent = [mp.mpf(index + 1) / (4 * dimension) for index in range(dimension)]
        normal = mp.sqrt(1 - sum(value ** 2 for value in tangent))
        density = mp.mpc(2, 3)
        flat_trace = density / normal
        assert mp.almosteq(normal * abs(flat_trace) ** 2, abs(density) ** 2 / normal)
        assert mp.almosteq(normal * flat_trace, density)
    spacing = mp.mpf("0.47")
    for difference in (1, 2, 5):
        integral = mp.quad(lambda value: mp.exp(mp.j * spacing * difference * value),
                           [0, 2 * mp.pi / spacing])
        assert abs(integral) < mp.mpf("1e-45")


def check_dyadic_algebra():
    size, frequency, derivative, profile, laplacian = sp.symbols("b p d c l", positive=True)
    gradient = (derivative / size + sp.I * frequency * profile) / frequency
    second = (laplacian / size ** 2 + 2 * sp.I * frequency * derivative / size
              - frequency ** 2 * profile) / frequency
    reduced = sp.symbols("q", positive=True)
    assert sp.simplify(gradient.subs(frequency, reduced / size)
                       - (derivative / reduced + sp.I * profile)) == 0
    assert sp.simplify(size * second.subs(frequency, reduced / size)
                       - (laplacian / reduced + 2 * sp.I * derivative - reduced * profile)) == 0
    on_plateau = (sp.Abs(gradient) ** 2 - sp.Abs(second) ** 2).subs(
        {derivative: 0, laplacian: 0, profile: 1})
    assert sp.simplify(on_plateau - 1 + frequency ** 2) == 0
    index = sp.symbols("j", integer=True, nonnegative=True)
    for dimension in range(2, 9):
        assert size ** dimension * size ** (-dimension) == 1
        assert sp.summation(2 ** ((1 - dimension) * index), (index, 0, sp.oo)) <= 2
    fourier = sp.Matrix([[1, 0], [0, 1], [0, 0]])
    error = sp.Matrix([[sp.I, 1], [0, -sp.I], [1, 0]]) / 5
    synthesis = fourier + error
    balance = synthesis * synthesis.H - fourier * fourier.H
    assert sp.simplify(balance - fourier * error.H - error * fourier.H - error * error.H) == sp.zeros(3)
    assert fourier.H * fourier == sp.eye(2)


def check_duality():
    first = [1, 1, 3, 3, 4, 4, 7, 7, 8]
    second = [2, 2, 2, 4, 5, 6, 6, 8, 9]

    def mean(spectrum, level):
        return sum(max(level - value, 0) for value in spectrum)

    for rank in range(1, len(first) + 1):
        below, above = first[rank - 1], second[rank - 1]
        for spectrum in (first, second):
            assert sum(spectrum[:rank]) == max(rank * level - mean(spectrum, level)
                                               for level in range(12))
        partial = sum(second[:rank]) - sum(first[:rank])
        assert mean(first, below) - mean(second, below) <= partial
        assert mean(first, above) - mean(second, above) >= partial


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE; checks require assertions.")
    check_plate()
    check_packet_frame()
    check_dyadic_algebra()
    check_duality()
    print("PASS: pair and scaling algebra; sampled Fourier grids, lattices, matrix and spectra")
