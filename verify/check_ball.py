"""Ball spectra: symbolic vector identities and independent Bessel/root counts."""

from functools import lru_cache
from math import comb

import mpmath as mp
import sympy as sp


def near(first, second, epsilon="1e-38"):
    assert abs(first - second) <= mp.mpf(epsilon) * (1 + abs(first) + abs(second)), (first, second)


def check_spherical_curl():
    radial, polar, azimuth = sp.symbols("r theta phi", positive=True)
    degree = sp.symbols("ell", integer=True, positive=True)
    scalar = sp.Function("Y")(polar, azimuth)
    profile = sp.Function("f")(radial)
    sine = sp.sin(polar)
    gradient = sp.Matrix([0, scalar.diff(polar), scalar.diff(azimuth) / sine])
    normal = sp.Matrix([1, 0, 0])

    def curl(vector):
        return sp.Matrix([
            ((sine * vector[2]).diff(polar) - vector[1].diff(azimuth)) / (radial * sine),
            (vector[0].diff(azimuth) / sine - (radial * vector[2]).diff(radial)) / radial,
            ((radial * vector[1]).diff(radial) - vector[0].diff(polar)) / radial,
        ])

    def divergence(vector):
        return ((radial ** 2 * vector[0]).diff(radial) / radial ** 2
                + ((sine * vector[1]).diff(polar) + vector[2].diff(azimuth)) / (radial * sine))

    def substitute_harmonic(vector):
        identity = -sine ** 2 * (degree * (degree + 1) * scalar + scalar.diff(polar, 2)
                                 + sp.cot(polar) * scalar.diff(polar))
        return vector.subs(scalar.diff(azimuth, 2), identity).applyfunc(sp.simplify)

    toroidal = curl(radial * profile * scalar * normal)
    poloidal = curl(toroidal)
    assert sp.simplify(divergence(toroidal)) == sp.simplify(divergence(poloidal)) == 0
    assert (toroidal + profile * normal.cross(gradient)).applyfunc(sp.simplify) == sp.zeros(3, 1)
    predicted = (degree * (degree + 1) * profile * scalar * normal
                 + (radial * profile).diff(radial) * gradient) / radial
    assert substitute_harmonic(poloidal - predicted) == sp.zeros(3, 1)
    harmonic_gradient = radial ** (degree - 1) * (degree * scalar * normal + gradient)
    harmonic = predicted.subs(profile, radial ** degree).doit()
    assert (harmonic - (degree + 1) * harmonic_gradient).applyfunc(sp.simplify) == sp.zeros(3, 1)
    laplace = (profile.diff(radial, 2) + 2 * profile.diff(radial) / radial
               - degree * (degree + 1) * profile / radial ** 2)
    assert (curl(predicted) - laplace * normal.cross(gradient)).applyfunc(sp.simplify) == sp.zeros(3, 1)


def multiplicity(dimension, degree):
    if degree < 0:
        return 0
    return comb(degree + dimension - 1, degree) - (
        comb(degree + dimension - 3, degree - 2) if degree >= 2 else 0)


@lru_cache(None)
def bessel_root(twice_order, index):
    return mp.besseljzero(mp.mpf(twice_order) / 2, index)


def count_zeros(twice_order, frequency):
    count = 0
    while bessel_root(twice_order, count + 1) <= frequency:
        count += 1
    return count


def spherical(degree, argument):
    return mp.sqrt(mp.pi / (2 * argument)) * mp.besselj(degree + mp.mpf("0.5"), argument)


def check_ball3():
    first = bessel_root(3, 1)
    near(first, mp.mpf("4.49340945790906417530788092728032208221558387229"))
    near(mp.tan(first), first)
    assert mp.pi < first < 2 * mp.pi
    for degree in range(0, 8):
        for index in (1, 2, 4):
            dirichlet = bessel_root(2 * degree + 1, index)
            clamped = bessel_root(2 * degree + 3, index)
            near(spherical(degree, dirichlet), 0)
            boundary = spherical(degree, clamped)
            assert abs(boundary) > mp.mpf("1e-6")

            def profile(radial):
                return spherical(degree, radial * clamped) - boundary * radial ** degree

            def laplacian(function, radial):
                return (mp.diff(function, radial, 2) + 2 * mp.diff(function, radial) / radial
                        - degree * (degree + 1) * function(radial) / radial ** 2)

            def residual(radial):
                return laplacian(profile, radial) + clamped ** 2 * profile(radial)

            near(profile(1), 0)
            near(mp.diff(profile, 1), 0)
            near(mp.diff(lambda radial: radial * profile(radial), 1), 0)
            position = mp.mpf("0.643")
            near(laplacian(residual, position), 0)
            if degree:
                pressure = -clamped ** 2 * boundary * (degree + 1)
                near(degree * (degree + 1) * residual(position) / position,
                     pressure * degree * position ** (degree - 1))
                near(mp.diff(lambda radial: radial * residual(radial), position) / position,
                     pressure * position ** (degree - 1))
    direct = (count_zeros(1, first), count_zeros(3, first), count_zeros(5, first))
    assert direct == (1, 1, 0)
    assert 2 * direct[0] - 3 * direct[1] == -1


def check_radial_equations():
    for dimension in range(2, 10):
        shift = mp.mpf(dimension - 2) / 2
        for degree in (0, 1, 2, 5, 8):
            order = degree + shift
            for frequency in map(mp.mpf, ("2.1", "7.7", "14.03")):
                def radial_factor(radius):
                    return radius ** (-shift) * mp.besselj(order, frequency * radius)

                def transformed(radius):
                    return radius ** ((dimension - 1) / 2) * radial_factor(radius)

                boundary = radial_factor(1)
                derivative = mp.diff(radial_factor, 1) - degree * boundary
                near(derivative, -frequency * mp.besselj(order + 1, frequency))
                pressure = derivative / boundary + frequency ** 2 / (2 * degree + dimension)
                near(pressure, -frequency ** 2 * mp.besselj(order + 2, frequency)
                     / ((2 * degree + dimension) * boundary))
                radius = mp.mpf("0.79")
                near(mp.diff(transformed, radius, 2) + frequency ** 2 * transformed(radius),
                     (order ** 2 - mp.mpf("0.25")) * transformed(radius) / radius ** 2)
    order, frequency = sp.symbols("nu k", positive=True)
    previous, current = sp.Integer(0), sp.Integer(1)
    for spacing in range(1, 14):
        polynomial = sp.Poly(current, order)
        assert polynomial.degree() == spacing - 1
        assert sp.simplify(polynomial.LC() - (2 / frequency) ** (spacing - 1)) == 0
        previous, current = current, sp.expand(2 * (order + spacing) * current / frequency - previous)


def check_counts():
    for dimension in range(2, 10):
        for degree in range(40):
            if dimension >= 3:
                assert (multiplicity(dimension, degree) - multiplicity(dimension, degree - 1)
                        == multiplicity(dimension - 1, degree))
        for frequency in map(mp.mpf, ("4.7", "8.9", "16.4", "24.1")):
            dirichlet, buckling, stokes, pressure = 0, 0, 0, 0
            gap, stokes_gap, toroidal, poloidal = 0, 0, 0, 0
            for degree in range(int(frequency) + 2):
                twice = 2 * degree + dimension - 2
                order = mp.mpf(twice) / 2
                count, next_count, after = [count_zeros(twice + offset, frequency)
                                            for offset in (0, 2, 4)]
                assert count >= next_count >= after >= count - 1
                assert count - after == int(mp.besselj(order + 2, frequency)
                                            / mp.besselj(order, frequency) < 0)
                weight = multiplicity(dimension, degree)
                following = multiplicity(dimension, degree + 1)
                dirichlet += weight * count
                buckling += weight * next_count
                stokes += (dimension * weight - following - int(degree == 1)) * count
                pressure += following * (count - after)
                gap += (weight - multiplicity(dimension, degree - 1)) * count
                stokes_gap += (following - weight + int(degree == 1)) * count
                if degree:
                    toroidal += (2 * degree + 1) * count
                    poloidal += (2 * degree + 1) * next_count
            assert dimension * dirichlet - stokes - buckling == pressure
            assert dirichlet - buckling == gap
            assert (dimension - 1) * dirichlet - stokes == stokes_gap
            if dimension == 2:
                assert stokes == buckling
            if dimension == 3:
                assert stokes == toroidal + poloidal
                print(f"k={float(frequency):4.1f} D={dirichlet} B={buckling} "
                      f"S={stokes} (T={toroidal}, P={poloidal})")


if __name__ == "__main__":
    mp.mp.dps = 55
    check_spherical_curl()
    check_ball3()
    check_radial_equations()
    check_counts()
    print("PASS: Bessel, clamping, pressure, toroidal/poloidal fields, multiplicities, endpoint")
