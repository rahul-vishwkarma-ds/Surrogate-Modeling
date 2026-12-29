"""The committed report shows the numbers of the committed runs, data and models."""

from make_report import NAME, OUT_DIR, collect, latex, markdown


def test_the_report_is_up_to_date():
    results = collect()
    for ending, written in (("tex", latex(results)), ("md", markdown(results))):
        assert (OUT_DIR / f"{NAME}.{ending}").read_text() == written, "run python scripts/make_report.py"
