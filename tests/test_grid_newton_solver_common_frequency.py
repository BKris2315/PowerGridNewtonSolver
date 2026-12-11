import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.newton_sparse.grid_newton_solver import GridNewtonSolver
from scripts.solver_parameter_cli import script_default_solver_parameters
from src.eigenvalues.stability_analysis_refactored import (
    full_state_to_reduced_state,
    original_jacobian_from_full_state,
    reduced_state_to_full_state,
)


def _build_synthetic_network(workdir: Path) -> tuple[Path, Path, np.ndarray, int, int]:
    """10-node synthetic network (3 generators, 7 loads), ring + 2 chords.

    Same network used to validate the math in
    ``notebooks/bifurc_power/no_slack_common_frequency_prototype.ipynb``.
    """
    n_gen, n_load = 3, 7
    n_nodes = n_gen + n_load

    gen_power = np.array([15.0, 10.0, 8.0])
    load_power = np.full(n_load, -33.0 / n_load)
    base_power = np.concatenate([gen_power, load_power])

    load_damping = np.full(n_nodes, 0.01)
    gen_damping = np.concatenate([np.full(n_gen, 0.05), np.zeros(n_load)])
    inertia = np.concatenate([[0.5, 0.4, 0.3], np.zeros(n_load)])

    nodes_df = pd.DataFrame(
        {
            "name": [f"node{i}" for i in range(n_nodes)],
            "theta": np.zeros(n_nodes),
            "power": base_power,
            "load_damping": load_damping,
            "gen_damping": gen_damping,
            "inertia": inertia,
            "id": np.arange(n_nodes),
            "country": ["XX"] * n_nodes,
        }
    )

    rng = np.random.default_rng(7)
    ring_edges = [(i, (i + 1) % n_nodes) for i in range(n_nodes)]
    chords = [(0, 5), (2, 7)]
    edges = ring_edges + chords
    bij_vals = rng.uniform(40.0, 200.0, size=len(edges))
    lines_df = pd.DataFrame(
        {
            "nodei": [e[0] for e in edges],
            "nodej": [e[1] for e in edges],
            "bij": bij_vals,
        }
    )

    nodes_csv = (workdir / "nodes.csv").resolve()
    lines_csv = (workdir / "lines.csv").resolve()
    nodes_df.to_csv(nodes_csv, index=False)
    lines_df.to_csv(lines_csv, index=False)
    return nodes_csv, lines_csv, base_power, n_gen, n_nodes


class GridNewtonSolverPowerBalanceModesTest(unittest.TestCase):
    def setUp(self):
        self._tmpdir = TemporaryDirectory()
        workdir = Path(self._tmpdir.name)
        self.nodes_csv, self.lines_csv, self.base_power, self.n_gen, self.n_nodes = _build_synthetic_network(workdir)
        self.workdir = workdir
        self.fixed_node = self.n_nodes - 1
        self.params = script_default_solver_parameters()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _make(self, power_balance_mode="single_slack"):
        return GridNewtonSolver.from_node_line_csvs(
            self.nodes_csv,
            self.lines_csv,
            params=self.params,
            workdir=str(self.workdir),
            n_gen=self.n_gen,
            use_extra_power=False,
            power_balance_mode=power_balance_mode,
        )

    def test_single_slack_remains_default(self):
        solver = self._make()
        self.assertEqual(solver.n_freq_reduced, solver.n_generators)
        self.assertEqual(solver.Nt, solver.n_nodes - 1 + solver.n_generators)
        self.assertEqual(solver.Nt0, solver.n_nodes + solver.n_generators)

        explicit = self._make("single_slack")
        default_matrix, default_rhs = solver.build_reduced_system()
        explicit_matrix, explicit_rhs = explicit.build_reduced_system()
        np.testing.assert_array_equal(default_matrix.toarray(), explicit_matrix.toarray())
        np.testing.assert_array_equal(default_rhs, explicit_rhs)

    def test_common_frequency_sizes(self):
        solver = self._make("common_frequency")
        self.assertEqual(solver.n_freq_reduced, 1)
        self.assertEqual(solver.Nt, solver.n_nodes)
        self.assertEqual(solver.Nt0, solver.n_nodes + solver.n_generators)

    def test_balanced_power_matches_base_solver(self):
        delta = 5.0
        inc_idx = [0]
        red_idx = [3, 4]
        power = self.base_power.copy()
        power[inc_idx] += delta
        weights = np.abs(self.base_power[red_idx]) / np.abs(self.base_power[red_idx]).sum()
        power[red_idx] -= weights * delta
        self.assertLess(abs(power.sum()), 1e-9)

        old = self._make()
        old.set_node_power(np.arange(self.n_nodes, dtype=np.int64), power)
        result_old = old.solve_fixed_point(store_jacobian=False)
        self.assertTrue(result_old.converged)

        new = self._make("common_frequency")
        new.set_node_power(np.arange(self.n_nodes, dtype=np.int64), power)
        result_new = new.solve_fixed_point(store_jacobian=False)
        self.assertTrue(result_new.converged)

        theta_old = result_old.last_fixed_point[: self.n_nodes]
        theta_new = result_new.last_fixed_point[: self.n_nodes]
        theta_old -= theta_old[self.fixed_node]
        theta_new -= theta_new[self.fixed_node]
        self.assertLess(np.max(np.abs(theta_old - theta_new)), 1e-9)
        self.assertLess(abs(new.omega_c), 1e-9)

    def test_one_sided_power_gives_no_dropped_equation(self):
        delta = 5.0
        power = self.base_power.copy()
        power[0] += delta

        old = self._make()
        old.set_node_power(np.arange(self.n_nodes, dtype=np.int64), power)
        result_old = old.solve_fixed_point(store_jacobian=False)
        diag_old = old.check_power_balance(result_old.last_fixed_point)
        # The base solver silently concentrates the entire imbalance at fixed_node.
        self.assertAlmostEqual(diag_old.slack_power, delta, places=6)

        new = self._make("common_frequency")
        new.set_node_power(np.arange(self.n_nodes, dtype=np.int64), power)
        result_new = new.solve_fixed_point(store_jacobian=False)
        self.assertTrue(result_new.converged)

        expected_omega_c = delta / new.d.sum()
        self.assertAlmostEqual(new.omega_c, expected_omega_c, places=6)

        diag_new = new.check_dynamic_balance()
        self.assertEqual(diag_new.residual.shape[0], self.n_nodes)
        self.assertLess(np.max(np.abs(diag_new.residual)), 1e-8)

    def test_check_jacobian_finite_difference(self):
        # Uses the base class's existing finite-difference validator on the
        # new reduced assembly -- catches sign/indexing mistakes automatically.
        power = self.base_power.copy()
        power[0] += 5.0
        new = self._make("common_frequency")
        new.set_node_power(np.arange(self.n_nodes, dtype=np.int64), power)
        new.solve_fixed_point(store_jacobian=False)
        result = new.check_jacobian(max_columns=None)
        self.assertLess(result.relative_frobenius_error, 1e-6)

    def test_full_state_round_trip(self):
        new = self._make("common_frequency")
        new.x[:] = np.linspace(-0.1, 0.1, new.Nt)
        x_before = new.x.copy()
        full = new._full_state()
        new.set_state_from_full(full)
        np.testing.assert_allclose(new.x, x_before)

    def test_original_jacobian_shape_and_zero_mode_both_modes(self):
        power = self.base_power.copy()
        power[0] += 5.0

        for mode in ("single_slack", "common_frequency"):
            solver = self._make(mode)
            solver.set_node_power(np.arange(self.n_nodes, dtype=np.int64), power)
            result = solver.solve_fixed_point(store_jacobian=False)
            self.assertTrue(result.converged)

            jacobian, _ = original_jacobian_from_full_state(solver, result.last_fixed_point)
            expected_shape = (self.n_nodes + self.n_gen, self.n_nodes + self.n_gen)
            self.assertEqual(jacobian.shape, expected_shape)

            eigvals = np.linalg.eigvals(jacobian.toarray())
            self.assertLess(np.min(np.abs(eigvals)), 1e-6, f"{mode} missing near-zero rotation mode")

    def test_stability_module_state_conversion_generic(self):
        power = self.base_power.copy()
        power[0] += 5.0

        for mode in ("single_slack", "common_frequency"):
            solver = self._make(mode)
            solver.set_node_power(np.arange(self.n_nodes, dtype=np.int64), power)
            result = solver.solve_fixed_point(store_jacobian=False)
            full_state = result.last_fixed_point

            reduced = full_state_to_reduced_state(solver, full_state)
            self.assertEqual(reduced.shape[0], solver.Nt)

            round_trip = reduced_state_to_full_state(solver, solver.x)
            np.testing.assert_allclose(round_trip, full_state, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
