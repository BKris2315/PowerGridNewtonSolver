import unittest

import numpy as np
import pandas as pd

from scripts.split_region_boundary_slack_proxies import (
    boundary_bifurcation_args,
    build_boundary_proxy_grid,
)


class BoundaryProxySplitTest(unittest.TestCase):
    def setUp(self):
        # Nodes 2 and 3 form the removed region.  Node 2 is its only endpoint
        # on the retained interface and starts as a load-type bus.
        theta = np.array([0.10, 0.00, -0.20, -0.25])
        lines = pd.DataFrame(
            {
                "nodei": [0, 1, 2],
                "nodej": [1, 2, 3],
                "bij": [2.0, 3.0, 4.0],
            }
        )
        power = np.zeros(4)
        for line in lines.itertuples(index=False):
            flow = line.bij * np.sin(theta[line.nodei] - theta[line.nodej])
            power[line.nodei] += flow
            power[line.nodej] -= flow
        self.nodes = pd.DataFrame(
            {
                "name": ["generator", "retained load", "border", "interior"],
                "theta": theta,
                "power": power,
                "load_damping": [0.1] * 4,
                "gen_damping": [0.2, 0.0, 0.0, 0.0],
                "inertia": [1.0, 0.0, 0.0, 0.0],
                "id": [0, 1, 2, 3],
                "country": ["AA", "AA", "BB", "BB"],
            }
        )
        self.lines = lines

    def test_keeps_only_removed_side_interface_endpoint(self):
        nodes, lines, boundary, mapping, summary = build_boundary_proxy_grid(
            self.nodes, self.lines, {"BB"}
        )

        self.assertEqual(set(nodes["original_id"]), {0, 1, 2})
        self.assertNotIn(3, mapping)
        self.assertEqual(boundary["original_id"].tolist(), [2])
        self.assertEqual(summary.interface_line_count, 1)
        self.assertEqual(len(lines), 2)

    def test_proxy_is_contiguous_generator_and_preserves_source_solution(self):
        nodes, _lines, boundary, _mapping, summary = build_boundary_proxy_grid(
            self.nodes, self.lines, {"BB"}
        )

        n_gen = summary.generator_count
        self.assertTrue((nodes.loc[: n_gen - 1, "inertia"] > 0.0).all())
        self.assertTrue((nodes.loc[: n_gen - 1, "gen_damping"] > 0.0).all())
        self.assertEqual(int(boundary.loc[0, "id"]), 1)
        self.assertAlmostEqual(summary.output_power_sum, 0.0, places=12)
        self.assertAlmostEqual(summary.max_abs_source_angle_residual, 0.0, places=12)
        self.assertEqual(
            boundary_bifurcation_args(boundary),
            "--increase-node-ids 1 --use-delta-power",
        )


if __name__ == "__main__":
    unittest.main()
