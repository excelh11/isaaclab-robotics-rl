"""지형 생성·난이도 커리큘럼·도메인 랜덤화 검사."""

from __future__ import annotations

import unittest

import numpy as np

from rl_lab.randomization import DomainRandomizationCfg, RandomizationCurriculum, RandomizationRange
from rl_lab.terrain import SubTerrainCfg, TerrainGenerator, TerrainGeneratorCfg, TerrainImporter


def make_generator(curriculum: bool = True) -> TerrainGenerator:
    cfg = TerrainGeneratorCfg(
        seed=3,
        curriculum=curriculum,
        size=(2.0, 2.0),
        num_rows=5,
        num_cols=2,
        horizontal_scale=0.1,
        sub_terrains={
            "flat": SubTerrainCfg(kind="flat"),
            "slope": SubTerrainCfg(kind="pyramid_slope", max_height=0.5, max_slope_deg=20.0),
            "rough": SubTerrainCfg(kind="random_rough", max_height=0.15),
            "stairs": SubTerrainCfg(kind="pyramid_stairs", max_height=0.4, step_height=0.06, step_width=0.25),
        },
    )
    return TerrainGenerator(cfg)


class TerrainTest(unittest.TestCase):
    def test_difficulty_increases_with_row(self) -> None:
        generator = make_generator()
        difficulties = [generator.difficulty(row) for row in range(generator.cfg.num_rows)]
        self.assertEqual(difficulties[0], 0.0)
        self.assertEqual(difficulties[-1], 1.0)
        self.assertTrue(all(b > a for a, b in zip(difficulties, difficulties[1:])))

    def test_grid_shape_and_origins(self) -> None:
        grid = make_generator().generate()
        cell = int(round(2.0 / 0.1))
        self.assertEqual(grid.heights.shape, (5 * cell, 2 * cell))
        self.assertEqual(grid.origins.shape, (5, 2, 3))
        np.testing.assert_allclose(grid.origins[1, 1, :2], [2.0, 2.0])

    def test_flat_row_is_zero_height(self) -> None:
        generator = make_generator(curriculum=False)
        grid = generator.generate()
        cell = int(round(2.0 / 0.1))
        flat_rows = [index for index, metric in enumerate(grid.metrics) if metric["kind"] == "flat"]
        self.assertTrue(flat_rows)
        for index in flat_rows[:4]:
            row, col = divmod(index, generator.cfg.num_cols)
            patch = grid.heights[row * cell : (row + 1) * cell, col * cell : (col + 1) * cell]
            self.assertAlmostEqual(float(np.abs(patch).max()), 0.0)

    def test_slope_grows_with_difficulty(self) -> None:
        generator = make_generator(curriculum=True)
        grid = generator.generate()
        slopes = [metric["max_slope_deg"] for metric in grid.metrics if metric["kind"] == "pyramid_slope"]
        self.assertGreaterEqual(len(slopes), 2)
        self.assertGreater(max(slopes), min(slopes))

    def test_slope_stays_within_configured_angle(self) -> None:
        generator = make_generator()
        grid = generator.generate()
        slopes = [metric["max_slope_deg"] for metric in grid.metrics if metric["kind"] == "pyramid_slope"]
        self.assertTrue(all(slope <= 20.0 + 1e-6 for slope in slopes))
        heights = [metric["max_height"] for metric in grid.metrics if metric["kind"] == "pyramid_slope"]
        self.assertTrue(all(height <= 0.5 + 1e-9 for height in heights))

    def test_curriculum_moves_within_bounds(self) -> None:
        grid = make_generator().generate()
        importer = TerrainImporter(grid, num_envs=8, rng=np.random.default_rng(0), max_init_level=1)
        self.assertTrue(np.all(importer.terrain_levels <= 1))
        env_ids = np.arange(8)
        importer.update_terrain_levels(env_ids, move_up=np.ones(8, dtype=bool), move_down=np.zeros(8, dtype=bool))
        np.testing.assert_array_equal(importer.terrain_levels, np.minimum(2, importer.terrain_levels))
        for _ in range(10):
            importer.update_terrain_levels(env_ids, move_up=np.ones(8, dtype=bool), move_down=np.zeros(8, dtype=bool))
        self.assertTrue(np.all(importer.terrain_levels == grid.origins.shape[0] - 1))
        importer.update_terrain_levels(env_ids, move_up=np.zeros(8, dtype=bool), move_down=np.ones(8, dtype=bool))
        self.assertTrue(np.all(importer.terrain_levels == grid.origins.shape[0] - 2))


class RandomizationTest(unittest.TestCase):
    def test_sample_within_range(self) -> None:
        cfg = DomainRandomizationCfg()
        sample = cfg.sample(np.random.default_rng(1), size=500)
        self.assertTrue(np.all((sample["mass_scale"] >= 0.8) & (sample["mass_scale"] <= 1.25)))
        self.assertTrue(np.all((sample["ground_friction"] >= 0.6) & (sample["ground_friction"] <= 1.2)))
        self.assertAlmostEqual(float(sample["mass_scale"].mean()), 1.025, places=1)

    def test_scale_zero_collapses_to_center(self) -> None:
        cfg = DomainRandomizationCfg(scale=0.0)
        low, high = cfg.mass_scale.scaled(cfg.scale)
        self.assertAlmostEqual(low, high)
        self.assertAlmostEqual(low, 1.025)
        sample = cfg.sample(np.random.default_rng(2), size=32)
        np.testing.assert_allclose(sample["mass_scale"], 1.025)

    def test_curriculum_widens_gradually(self) -> None:
        curriculum = RandomizationCurriculum(DomainRandomizationCfg(), start_iteration=10, full_iteration=50)
        self.assertEqual(curriculum.update(0), 0.0)
        self.assertGreater(curriculum.update(30), 0.0)
        self.assertEqual(curriculum.update(80), 1.0)
        low, high = curriculum.cfg.push_velocity.scaled(curriculum.cfg.scale)
        self.assertAlmostEqual(low, 0.2)
        self.assertAlmostEqual(high, 0.8)

    def test_range_scaling_keeps_center(self) -> None:
        span = RandomizationRange(0.5, 1.5)
        low, high = span.scaled(0.5)
        self.assertAlmostEqual((low + high) / 2, 1.0)
        self.assertAlmostEqual(high - low, 0.5)


if __name__ == "__main__":
    unittest.main()
