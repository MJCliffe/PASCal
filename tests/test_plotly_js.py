"""Checks that every plot is drawn, by the plotly.js that belongs to the installed plotly.

plotly.py 6 and later writes figures that older versions of plotly.js draw as blank plots without any error, so
the pages must not load plotly.js from anywhere else.
"""

import re
import threading

import plotly.offline
import pytest
from PASCal.app import app
from werkzeug.serving import make_server

PLOTS = {
    "Temperature": ("sample_T", ["PlotStrain", "PlotVolume", "PlotIndic"]),
    "Pressure": ("sample_p", ["PlotStrain", "PlotVolume", "PlotIndic", "PlotDeriv"]),
    "Electrochemical": (
        "sample_q",
        ["PlotStrain", "PlotVolume", "PlotIndic", "PlotDeriv", "PlotResidual"],
    ),
}


@pytest.fixture(params=PLOTS)
def form(request):
    """The web form filled in with sample data, and the plots its results page should show."""
    sample, plots = PLOTS[request.param]
    return {
        "DataType": request.param,
        "EulerianStrain": "True",
        "FiniteStrain": "True",
        "UsePc": "False",
        "PcVal": "",
        "DegPolyCap": "4",
        "DegPolyVol": "5",
        "data": request.getfixturevalue(sample),
    }, plots


def test_page_uses_packaged_plotly_js(form):
    client = app.test_client()
    page = client.post("/output", data=form[0]).text
    (source,) = re.findall(r"<script src=[\"'](.*?)[\"']", page)
    assert source.startswith("/")
    assert "Plotly.plot(" not in page  # removed in plotly.js 2

    response = client.get(source)
    assert response.status_code == 200
    assert response.mimetype == "text/javascript"
    assert response.text == plotly.offline.get_plotlyjs()

    compressed = client.get(source, headers={"Accept-Encoding": "gzip"})
    assert compressed.headers["Content-Encoding"] == "gzip"
    assert len(compressed.data) < len(response.data) / 2


def test_favicon():
    assert app.test_client().get("/favicon.ico").status_code == 200


@pytest.fixture(scope="module")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        for options in ({}, {"channel": "chrome"}):
            try:
                browser = playwright.chromium.launch(**options)
                break
            except sync_api.Error:
                continue
        else:
            pytest.skip("No browser. Run: playwright install chromium")
        yield browser
        browser.close()


@pytest.fixture(scope="module")
def url():
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_every_plot_is_drawn_in_a_browser(browser, url, form):
    """Submits the form in a real browser and checks that every series has been drawn."""
    data, plots = form
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route(lambda address: not address.startswith(url), lambda route: route.abort())
    page.goto(url)
    page.evaluate(
        """data => {
            const form = document.createElement("form");
            form.method = "post";
            form.action = "/output";
            for (const [name, value] of Object.entries(data)) {
                const field = document.createElement("textarea");
                field.name = name;
                field.value = value;
                form.append(field);
            }
            document.body.append(form);
            form.submit();
        }""",
        data,
    )
    page.wait_for_selector(f"#{plots[-1]} .main-svg", timeout=60_000)
    page.wait_for_selector("#PlotIndic canvas", timeout=60_000)
    assert not errors

    for plot in plots:
        # What plotly.js made of each series. If it cannot read the numbers, it
        # hides the series or draws nothing.
        series = page.evaluate(
            """id => {
                const plot = document.getElementById(id);
                return plot._fullData.map((trace, i) => ({
                    type: trace.type,
                    visible: trace.visible,
                    points: trace.type.startsWith("scatter")
                        ? plot.calcdata[i].filter(p => trace.type === "scatter3d" || isFinite(p.x) && isFinite(p.y)).length
                        : trace.z.length,
                }));
            }""",
            plot,
        )
        assert series, plot
        for one in series:
            assert one["visible"] is True, (plot, one)
            assert one["points"] >= 1, (plot, one)
    page.close()
