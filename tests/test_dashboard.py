"""Smoke-test all Streamlit pages and both prediction forms."""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]
class DashboardTest(unittest.TestCase):
    def test_pages_and_forms(self):
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        self.assertFalse(at.exception)
        for page in ['01 · House price regression','02 · Country clustering','03 · NBA career classification']:
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception, page)
            if page.startswith(('01','03')):
                at.button[0].click().run()
                self.assertFalse(at.exception,page)
                self.assertFalse(at.error,page)
        at.slider[0].set_value(.70).run()
        self.assertFalse(at.exception)
if __name__=='__main__':unittest.main()
