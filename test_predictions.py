"""Regression checks for fictional example inputs (not medical validation)."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent / 'app.py')

def result(app):
    assert not app.exception, app.exception
    return next(m.value for m in app.markdown if m.value.startswith('<div class="hw-result"'))

def main():
    app = AppTest.from_file(APP).run()
    app.checkbox[0].check()
    app.button[0].click().run()
    assert 'Negative heart disease classification' in result(app)
    app.selectbox[0].set_value('Male')
    app.selectbox[1].set_value('ASY')
    app.selectbox[4].set_value('Y')
    app.selectbox[5].set_value('Flat')
    app.number_input[0].set_value(65)
    app.number_input[3].set_value(100)
    app.number_input[4].set_value(3.0)
    app.button[0].click().run()
    assert 'Positive heart disease classification' in result(app)
    app.radio[0].set_value('Lifestyle Risk Analysis').run()
    app.checkbox[0].check()
    app.button[0].click().run()
    assert 'Lower-risk classification' in result(app)
    app.number_input[0].set_value(65)
    for widget, value in zip(app.selectbox, ['Male','Yes','Poor','Yes','High']):
        widget.set_value(value)
    app.slider[0].set_value(0)
    app.slider[1].set_value(4.0)
    app.button[0].click().run()
    assert 'Higher-risk classification' in result(app)
    print('Both predicted labels verified through both Streamlit forms.')

if __name__ == '__main__':
    main()
