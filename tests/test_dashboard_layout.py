from neurosafe.dashboard_layout import METRIC_CSS, metric_grid


def test_metric_grid_preserves_full_labels_and_values():
    html = metric_grid([
        ("Motion SafetyGate", "SAFE_STOP"),
        ("Measured forward velocity", "0.123 m/s"),
        ("Decoded EEG command", "REST / STOP"),
    ])
    assert html.count('class="ns-metric-card"') == 3
    assert "Motion SafetyGate" in html
    assert "SAFE_STOP" in html
    assert "0.123 m/s" in html
    assert "REST / STOP" in html
    assert "auto-fit" in METRIC_CSS
    assert "overflow-wrap: anywhere" in METRIC_CSS


def test_metric_grid_escapes_untrusted_telemetry():
    html = metric_grid([("<label>", '<script>alert("x")</script>')])
    assert "<script>" not in html
    assert "&lt;label&gt;" in html
    assert "&lt;script&gt;" in html
