"""Smoke tests for the Streamlit dashboard using Streamlit's AppTest harness."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_streamlit_dashboard_renders_and_submits_prediction() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "AI-Based Disease Risk Prediction System" in at.title[0].value
    assert len(at.warning) >= 1  # Educational medical disclaimer is displayed

    # Submit the default prediction form and verify calibrated prediction output renders.
    submit_buttons = [b for b in at.button if b.label == "Estimate Calibrated Risk"]
    assert len(submit_buttons) == 1
    submit_buttons[0].click().run()

    assert not at.exception
    assert any("Calibrated Risk" in m.label for m in at.metric)


def test_streamlit_dashboard_switches_all_disease_modules() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    for disease_key in ("diabetes", "breast_cancer", "heart_disease"):
        module_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Disease Module")
        at = module_box.select(disease_key).run()
        assert not at.exception
        submit_buttons = [b for b in at.button if b.label == "Estimate Calibrated Risk"]
        assert len(submit_buttons) == 1
        at = submit_buttons[0].click().run()
        assert not at.exception
        assert any("Calibrated Risk" in m.label for m in at.metric)
