from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_every_sample_gives_a_result():
    app = AppTest.from_file(APP, default_timeout=180).run()
    for name in app.radio[1].options:
        app.radio[1].set_value(name).run()
        assert not app.exception and not app.error
        assert [m.label for m in app.metric] == ["Estimated bone age", "Recorded bone age"]
        print(name, [m.value for m in app.metric], app.caption[-3].value)
