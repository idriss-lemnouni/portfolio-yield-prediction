import pandas as pd
import pytest

from study import CLIMATE, HISTORY, RAINFALL, data_panel, forecast, rainfall


def test_monthly_rates_are_converted_with_actual_month_lengths():
    assert rainfall({"200002": 2.0, "200003": 1.0}, ["200002", "200003"]) == 89


def test_panel_and_disjoint_temporal_evaluation():
    panel = data_panel()
    assert len(panel) == 168
    assert panel.groupby("country").size().eq(42).all()
    assert (panel[RAINFALL] >= 0).all().all()
    assert "yield_t_ha" not in HISTORY + CLIMATE
    assert not panel[HISTORY + CLIMATE].isna().any().any()
    evaluation, result = forecast(panel)
    assert result["sizes"] == [128, 20, 20]
    assert set(evaluation.year) == set(range(2019, 2024))
    assert evaluation.prediction.between(evaluation.low, evaluation.high).all()
    assert result["empirical_coverage"] == pytest.approx(0.9)
