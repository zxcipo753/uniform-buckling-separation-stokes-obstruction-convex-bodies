"""Finite-flight algebra and examples, not a billiard or wave solver.

Exact: contact flux and extension, Hermitian block, determinant recurrence
and triangle algebra. Numerical (65 digits): six finite chains, an angular
integral and one nonplanar polygon. Jacobians, shear and a tangent-line
Hessian use exact sample data. Billiard recurrence, chain existence,
variable-graph estimates and simultaneous positivity are not tested.
"""

import mpmath as mp
import sympy as sp


def zero(expression):
    assert sp.simplify(sp.expand_complex(expression)) == 0, expression


def check_flux_and_extension():
    real_in, imag_in, real_out, imag_out = sp.symbols("a b c d", real=True)
    arriving = real_in + sp.I * imag_in
    leaving = real_out + sp.I * imag_out
    speed, tangential, depth = sp.symbols("r p y", positive=True)
    trace = (arriving + leaving) / sp.sqrt(speed)
    derivative = sp.I * sp.sqrt(speed) * (arriving - leaving)
    flux = sp.re(derivative * sp.conjugate(trace))
    zero(flux - 2 * sp.re(sp.I * arriving * sp.conjugate(leaving)))
    extension = trace * sp.exp(-tangential * depth)
    energy = sp.integrate(
        sp.expand_complex(sp.Abs(extension.diff(depth)) ** 2
                          + tangential ** 2 * sp.Abs(extension) ** 2),
        (depth, 0, sp.oo),
    )
    zero(energy - tangential * trace * sp.conjugate(trace))
    cost = tangential / speed
    vector = sp.Matrix([arriving, leaving])
    block = sp.Matrix([[cost, cost + sp.I], [cost - sp.I, cost]])
    zero((vector.H * block * vector)[0] - energy + flux)
    zero(block.det() + 1)


def check_chain():
    ratios = sp.symbols("h0:4", real=True)
    matrix = sp.zeros(3)
    for index in range(3):
        matrix[index, index] = ratios[index] + ratios[index + 1]
        if index:
            matrix[index - 1, index] = ratios[index] + sp.I
            matrix[index, index - 1] = ratios[index] - sp.I
    for size in range(1, 4):
        product = sp.prod(value + sp.I for value in ratios[:size + 1])
        zero(matrix[:size, :size].det() - sp.im(product.expand()))
    previous, current, real, imag = sp.symbols("prev curr a b", real=True)
    number = real + sp.I * imag
    first = sp.im(number * (previous + sp.I))
    second = sp.im(number * (previous + sp.I) * (current + sp.I))
    zero(second - (previous + current) * first + (1 + previous ** 2) * imag)
    for length in (2, 3, 4, 7, 12, 21):
        angles = [mp.pi * (1 + mp.mpf("0.17") * mp.sin(2 * index + 1))
                  for index in range(length + 1)]
        angles = [angle * (1 + mp.mpf("0.28") / length) / sum(angles) * mp.pi
                  for angle in angles]
        assert all(0 < angle < mp.pi / 2 for angle in angles)
        assert sum(angles[:-1]) < mp.pi < sum(angles)
        chain = mp.matrix(length)
        for index in range(length):
            chain[index, index] = mp.cot(angles[index]) + mp.cot(angles[index + 1])
            if index:
                chain[index - 1, index] = mp.cot(angles[index]) + mp.j
                chain[index, index - 1] = mp.cot(angles[index]) - mp.j
        determinant = mp.sin(sum(angles)) / mp.fprod(mp.sin(value) for value in angles)
        assert mp.almosteq(mp.det(chain), determinant, rel_eps=mp.mpf("1e-50"))
        eigenvalues, basis = mp.eighe(chain)
        assert eigenvalues[0] < 0 < eigenvalues[1]
        amplitudes = [0] + list(basis[:, 0]) + [0]
        gain = sum(2 * mp.re(mp.j * left * mp.conj(right))
                   - mp.cot(angle) * abs(left + right) ** 2
                   for left, right, angle in zip(amplitudes, amplitudes[1:], angles))
        assert abs(gain + eigenvalues[0]) < mp.mpf("1e-52")


def check_jacobians():
    for size in (1, 2, 3, 6):
        tangent = sp.Matrix([sp.Rational(index + 1, size ** 2 + 3) for index in range(size)])
        speed = sp.sqrt(1 - tangent.dot(tangent))
        graph = sp.eye(size).col_join(-tangent.T / speed)
        zero((graph.T * graph).det() * speed ** 2 - 1)
        direction = tangent.col_join(sp.Matrix([speed]))
        projection = sp.eye(size + 1) - direction * direction.T
        zero(projection[:size, :size].det() - speed ** 2)
        normal = sp.eye(size + 1)[:, size]
        reflected = direction - 2 * normal.dot(direction) * normal
        assert direction[:size, :] == reflected[:size, :]
        zero(reflected.dot(reflected) - 1)
        zero((direction - reflected).dot(direction - reflected) - 4 * speed ** 2)
        zero(speed * sp.sqrt((graph.T * graph).det()) - 1)
        slope = tangent / 10
        shear = sp.eye(size + 1)
        shear[size, :size] = slope.T
        zero(shear.det() - 1)
        gradient = sp.Matrix(range(1, size + 2))
        transformed = shear.inv().T * gradient
        assert transformed[:size, :] == gradient[:size, :] - slope * gradient[size]


def check_triangle_and_turning():
    side_a, side_b, side_c, speed = sp.symbols("a b c u", positive=True)
    perimeter = side_a + side_b + side_c
    curvature = speed * (side_b + side_c - side_a) / (2 * side_b * side_c)
    zero(speed ** 2 * (1 / side_b + 1 / side_c) - 2 * speed * curvature
         - speed ** 2 * side_a / (side_b * side_c))
    zero(perimeter * curvature - speed * ((side_b + side_c) ** 2 - side_a ** 2)
         / (2 * side_b * side_c))
    zero((2 * speed ** 3).diff(speed) - 6 * speed ** 2)
    unit = [sp.Matrix([1, 0]), sp.Matrix([-sp.Rational(1, 2), sp.sqrt(3) / 2]),
            sp.Matrix([-sp.Rational(1, 2), -sp.sqrt(3) / 2])]
    variables = sp.symbols("v0:3", real=True)
    vertices = [point + shift * sp.Matrix([-point[1], point[0]])
                for point, shift in zip(unit, variables)]
    length = sum(sp.sqrt((left - right).dot(left - right))
                 for left, right in zip(vertices, vertices[1:] + vertices[:1]))
    hessian = sp.hessian(length, variables).subs(dict.fromkeys(variables, 0))
    assert hessian == sp.sqrt(3) / 4 * (sp.ones(3) + sp.eye(3))
    vertices = [mp.matrix(coords) for coords in ((0, 0, 0), (1, 0, 0), (1, 2, 1), (0, 2, 0))]
    chords = [end - start for start, end in zip(vertices, vertices[1:] + vertices[:1])]
    directions = [edge / mp.norm(edge) for edge in chords]
    normals = [(first - second) / mp.norm(first - second)
               for first, second in zip(directions[-1:] + directions[:-1], directions)]
    assert abs(mp.det(mp.matrix([list(normals[0]), list(normals[1]), list(chords[0])]))) > 0
    assert sum(mp.asin(abs(mp.fdot(ray, normal)))
               for ray, normal in zip(directions, normals)) > mp.pi
    for point, normal in zip(vertices, normals):
        assert all(mp.fdot(other - point, normal) <= 0 for other in vertices)
    assert mp.almosteq(mp.quad(mp.acos, [0, 1]), 1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE; checks require assertions.")
    mp.mp.dps = 65
    check_flux_and_extension()
    check_chain()
    check_jacobians()
    check_triangle_and_turning()
    print("PASS: contact, determinant and triangle algebra; sampled chains, frames and polygon")
