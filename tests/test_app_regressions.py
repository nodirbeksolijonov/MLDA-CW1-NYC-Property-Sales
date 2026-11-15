"""Regression tests for bugs found in the Streamlit app.

Run from the project folder (takes a few minutes, the Model lab test trains two small models):
    python -m unittest tests.test_app_regressions -v

Each test drives the real app with Streamlit's test runner. "Fresh session" means a new AppTest,
which has no session state, like a person opening a shared link.
"""
import math
import re
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
SQFT_PER_M2 = 10.7639
HOMES = pd.read_csv(ROOT / "data" / "processed" / "homes_2025_clean.csv")


# ---- helpers ----
def bodies(element):
    """The HTML bodies of all st.html elements under an element."""
    for child in getattr(element, "children", {}).values():
        yield from bodies(child)
    body = getattr(getattr(element, "proto", None), "body", "")
    if isinstance(body, str) and body:
        yield body


def open_page(page, params=None, timeout=180):
    """A fresh session on one page, opened with the given page-address parameters."""
    at = AppTest.from_file(APP, default_timeout=timeout)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    at.run()
    at.switch_page(page)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def run(at):
    at.run()
    assert not at.exception, at.exception
    return at


def estimate(at):
    return next(re.search(r'class="value">([^<]+)', b).group(1) for b in bodies(at.main) if 'class="estimate"' in b)


def model_input(at):
    """The row the model received (the "What the model receives" table)."""
    return next(d.value for d in at.dataframe if "log_gross_sqft" in d.value.columns).iloc[0]


def area_input(at, field):
    return next(n for n in at.number_input if n.label.startswith(field))


def set_unit(at, unit):
    at.sidebar.radio[0].set_value(unit)
    return run(at)


def link(at):
    """The page address as it would be copied, as parameters for a fresh session."""
    return {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in dict(at.query_params).items()}


class SharedPredictorLinks(unittest.TestCase):
    """Bug 1: a link copied after a unit switch must give the same estimate in a fresh session."""

    def test_ft2_sizes_survive_unit_switch_and_shared_link(self):
        at = open_page("views/predictor.py")   # Queens, Flushing-North, 1-family, A1, 1945, Q4 by default
        area_input(at, "Gross").set_value(4960)
        run(at)
        price, sent = estimate(at), model_input(at)
        self.assertAlmostEqual(math.exp(sent["log_gross_sqft"]), 4960, places=6)
        self.assertAlmostEqual(math.exp(sent["log_land_sqft"]), 3990, places=6)

        set_unit(at, "m²")
        self.assertEqual(area_input(at, "Gross").value, 461)
        self.assertEqual(estimate(at), price)
        self.assertTrue(model_input(at).equals(sent))
        shared = link(at)
        self.assertEqual(shared.get("floor_sqft"), "4960")
        self.assertNotIn("floor", shared)

        fresh = open_page("views/predictor.py", shared)
        self.assertEqual(area_input(fresh, "Gross").value, 461)
        self.assertEqual(estimate(fresh), price)
        self.assertTrue(model_input(fresh).equals(sent))

    def test_m2_sizes_are_stored_exactly(self):
        at = open_page("views/predictor.py", {"unit": "m2"})
        area_input(at, "Gross").set_value(461)
        run(at)
        price, sent = estimate(at), model_input(at)
        self.assertAlmostEqual(math.exp(sent["log_gross_sqft"]), 461 * SQFT_PER_M2, places=6)
        shared = link(at)
        self.assertEqual(shared["floor_sqft"], "4962.1579")
        # the same link opened in ft²: shown rounded, but the model gets the exact size
        shared.pop("unit")
        fresh = open_page("views/predictor.py", shared)
        self.assertEqual(area_input(fresh, "Gross").value, 4962)
        self.assertEqual(estimate(fresh), price)
        self.assertAlmostEqual(model_input(fresh)["log_gross_sqft"], sent["log_gross_sqft"], places=9)

    def test_links_made_before_exact_sizes_still_work(self):
        old_m2 = open_page("views/predictor.py", {"floor": "461", "land": "371", "unit": "m2"})
        self.assertEqual(area_input(old_m2, "Gross").value, 461)
        self.assertAlmostEqual(math.exp(model_input(old_m2)["log_gross_sqft"]), 461 * SQFT_PER_M2, places=6)
        old_ft2 = open_page("views/predictor.py", {"floor": "3000"})
        self.assertEqual(area_input(old_ft2, "Gross").value, 3000)
        self.assertAlmostEqual(math.exp(model_input(old_ft2)["log_gross_sqft"]), 3000, places=6)


class SizesSurviveLeavingAHome(unittest.TestCase):
    """Streamlit forgets a widget that was not drawn in the last run. Going to another borough, neighbourhood or
    home type and back, or leaving the predictor and reopening it, must bring back the exact sizes, not the
    inputs' minimum (which would then be taken as a size typed by the visitor)."""

    # (unit, floor typed, land typed): in m² the exact sizes are not whole numbers of ft²
    UNITS = [("ft²", 4960, 2500), ("m²", 461, 233)]

    def away_and_back(self, go_away, come_back):
        for unit, floor, land in self.UNITS:
            with self.subTest(unit=unit):
                at = open_page("views/predictor.py", {"unit": "m2"} if unit == "m²" else None)
                area_input(at, "Gross").set_value(floor)
                run(at)
                area_input(at, "Land").set_value(land)
                run(at)
                price, sent = estimate(at), model_input(at)
                factor = SQFT_PER_M2 if unit == "m²" else 1
                self.assertAlmostEqual(math.exp(sent["log_gross_sqft"]), floor * factor, places=6)
                self.assertAlmostEqual(math.exp(sent["log_land_sqft"]), land * factor, places=6)

                go_away(at)
                run(at)
                if any(n.label.startswith("Gross") for n in at.number_input):   # still on the predictor
                    # the other home's inputs and the size the model gets agree with each other
                    self.assertEqual(area_input(at, "Gross").value,
                                     round(math.exp(model_input(at)["log_gross_sqft"]) / factor))
                come_back(at)
                run(at)
                self.assertEqual(area_input(at, "Gross").value, floor)
                self.assertEqual(area_input(at, "Land").value, land)
                self.assertTrue(model_input(at).equals(sent))
                self.assertEqual(estimate(at), price)

    def test_other_borough_and_back(self):
        self.away_and_back(lambda at: at.selectbox(key="pred_borough").set_value("Bronx"),
                           lambda at: at.selectbox(key="pred_borough").set_value("Queens"))

    def test_other_neighbourhood_and_back(self):
        self.away_and_back(lambda at: at.selectbox(key="pred_nb_Queens").set_value("ASTORIA"),
                           lambda at: at.selectbox(key="pred_nb_Queens").set_value("FLUSHING-NORTH"))

    def test_other_home_type_and_back(self):
        self.away_and_back(lambda at: at.selectbox(key="pred_type").set_value("2-family"),
                           lambda at: at.selectbox(key="pred_type").set_value("1-family"))

    def test_leave_the_predictor_and_reopen(self):
        self.away_and_back(lambda at: at.switch_page("views/dashboard.py"),
                           lambda at: at.switch_page("views/predictor.py"))

    def test_unit_switch_while_away(self):
        """Leave, switch the unit on another page, come back: the sizes are the same, shown in the new unit."""
        at = open_page("views/predictor.py")
        area_input(at, "Gross").set_value(4960)
        run(at)
        price, sent = estimate(at), model_input(at)
        at.switch_page("views/dashboard.py")
        run(at)
        set_unit(at, "m²")
        at.switch_page("views/predictor.py")
        run(at)
        self.assertEqual(area_input(at, "Gross").value, 461)
        self.assertTrue(model_input(at).equals(sent))
        self.assertEqual(estimate(at), price)


class AllInputsSurviveNavigation(unittest.TestCase):
    """Every predictor input keeps its value when another page is opened and the predictor reopened, and the
    page address then still describes the same home, so a fresh session opened from it shows the same."""

    def describe_home(self, at, unknown_size):
        """Non-default values for every input (defaults: Queens, East New York in Brooklyn, first ZIP and class,
        typical year, Q4, typical sizes, size known)."""
        steps = [
            lambda: at.selectbox(key="pred_borough").set_value("Brooklyn"),
            lambda: at.selectbox(key="pred_nb_Brooklyn").set_value("BAY RIDGE"),
            lambda: at.selectbox(key="pred_zip_Brooklyn_BAY RIDGE").set_value("11220"),
            lambda: at.selectbox(key="pred_type").set_value("2-family"),
            lambda: at.selectbox(key="pred_class_2-family").set_value("B3"),
            lambda: area_input(at, "Year").set_value(1931),
            lambda: at.selectbox(key="pred_quarter").set_value(2),
            lambda: area_input(at, "Gross").set_value(2750 if area_input(at, "Gross").label.endswith("(ft²)") else 255),
            lambda: area_input(at, "Land").set_value(2100 if area_input(at, "Land").label.endswith("(ft²)") else 195),
        ]
        if unknown_size:
            steps.append(lambda: next(c for c in at.checkbox if c.label.startswith("Floor and land")).check())
        for step in steps:
            step()
            run(at)

    def snapshot(self, at):
        sizes_box = next(c for c in at.checkbox if c.label.startswith("Floor and land"))
        return {
            "borough": at.selectbox(key="pred_borough").value,
            "neighbourhood": at.selectbox(key="pred_nb_Brooklyn").value,
            "zip": at.selectbox(key="pred_zip_Brooklyn_BAY RIDGE").value,
            "type": at.selectbox(key="pred_type").value,
            "class": at.selectbox(key="pred_class_2-family").value,
            "year": area_input(at, "Year").value,
            "quarter": at.selectbox(key="pred_quarter").value,
            "floor": area_input(at, "Gross").value,
            "land": area_input(at, "Land").value,
            "size unknown": sizes_box.value,
        }

    def test_inputs_model_row_and_estimate_survive_leaving_and_returning(self):
        for unit in ("ft²", "m²"):
            for unknown_size in (False, True):
                with self.subTest(unit=unit, unknown_size=unknown_size):
                    at = open_page("views/predictor.py", {"unit": "m2"} if unit == "m²" else None)
                    self.describe_home(at, unknown_size)
                    before, sent, price = self.snapshot(at), model_input(at), estimate(at)
                    self.assertEqual(before["size unknown"], unknown_size)
                    self.assertEqual((sent["borough_name"], sent["neighborhood"], sent["zip_code"]),
                                     ("Brooklyn", "BAY RIDGE", "11220"))
                    self.assertEqual((sent["home_type"], sent["building_class_at_time_of_sale"],
                                      sent["sale_quarter"]), ("2-family", "B3", 2))
                    self.assertEqual(sent["building_age"], 2025 - 1931)
                    if unknown_size:
                        self.assertTrue(math.isnan(sent["log_gross_sqft"]))
                    else:
                        factor = SQFT_PER_M2 if unit == "m²" else 1
                        floor = 2750 if unit == "ft²" else 255
                        self.assertAlmostEqual(math.exp(sent["log_gross_sqft"]), floor * factor, places=6)

                    # leave through two other pages, then come back
                    for page in ("views/dashboard.py", "views/performance.py", "views/predictor.py"):
                        at.switch_page(page)
                        run(at)
                    self.assertEqual(at.selectbox(key="pred_borough").value, "Brooklyn")   # checked first: the
                    self.assertEqual(at.selectbox(key="pred_type").value, "2-family")      # other inputs depend on it
                    self.assertEqual(self.snapshot(at), before)
                    self.assertTrue(model_input(at).equals(sent))
                    self.assertEqual(estimate(at), price)

                    # the address written after returning opens the same home in a fresh session
                    fresh = open_page("views/predictor.py", link(at))
                    self.assertEqual(self.snapshot(fresh)["size unknown"], unknown_size)
                    if not unknown_size:
                        self.assertEqual(self.snapshot(fresh), before)
                    self.assertTrue(model_input(fresh).equals(sent))
                    self.assertEqual(estimate(fresh), price)


class ComparablesStayInBorough(unittest.TestCase):
    """Bug 2: neighbourhood names repeat across boroughs (Sunnyside is in Queens and Staten Island)."""

    def check(self, borough, home_type):
        at = open_page("views/predictor.py", {"borough": borough, "nb": "SUNNYSIDE", "type": home_type})
        self.assertEqual(at.selectbox(key=f"pred_nb_{borough}").value, "SUNNYSIDE")
        comps = next(d.value for d in at.dataframe if "Price" in d.value.columns)
        sales = HOMES[(HOMES["neighborhood"] == "SUNNYSIDE") & (HOMES["home_type"] == home_type)]
        here, elsewhere = sales[sales["borough_name"] == borough], sales[sales["borough_name"] != borough]
        prices = comps["Price"].str.replace(r"[$,]", "", regex=True).astype(float)
        self.assertGreater(len(comps), 0)
        for p in prices:
            self.assertTrue((here["sale_price"] - p).abs().lt(1).any(), f"{p} is not a {borough} Sunnyside sale")
        # the typical year built (a neighbourhood default) comes from this borough's sales only
        year = area_input(at, "Year").value
        expected = int(here["year_built"].median()) if len(here) >= 3 else None
        if expected is not None:
            self.assertEqual(year, expected)
        return prices, elsewhere

    def test_queens_sunnyside(self):
        prices, staten_island = self.check("Queens", "1-family")
        only_si = set(staten_island["sale_price"]) - set(HOMES.loc[(HOMES.neighborhood == "SUNNYSIDE")
                                                                    & (HOMES.borough_name == "Queens"), "sale_price"])
        self.assertFalse(any(abs(p - q) < 1 for p in prices for q in only_si))

    def test_staten_island_sunnyside(self):
        self.check("Staten Island", "1-family")


class UnitSwitchBoundaries(unittest.TestCase):
    """Bug 3: limits are the same areas in both units, so switching never cuts off a size."""

    CASES = [  # (field, starting unit, value typed)
        ("Gross", "m²", 28), ("Gross", "m²", 1858), ("Land", "m²", 19), ("Land", "m²", 4645),
        ("Gross", "ft²", 300), ("Gross", "ft²", 20000), ("Land", "ft²", 200), ("Land", "ft²", 50000),
        ("Gross", "m²", 461), ("Land", "ft²", 3333),
    ]

    def test_limits_match_across_units(self):
        at = open_page("views/predictor.py")
        ft2 = {f: (area_input(at, f).min, area_input(at, f).max) for f in ("Gross", "Land")}
        set_unit(at, "m²")
        m2 = {f: (area_input(at, f).min, area_input(at, f).max) for f in ("Gross", "Land")}
        for f in ("Gross", "Land"):
            lo, hi = m2[f]
            self.assertGreaterEqual(lo * SQFT_PER_M2, ft2[f][0])   # smallest m² value is allowed in ft²
            self.assertLessEqual(hi * SQFT_PER_M2, ft2[f][1])      # largest m² value is allowed in ft²
            self.assertLess((lo - 1) * SQFT_PER_M2, ft2[f][0])     # and the m² range is not narrower than needed
            self.assertGreater((hi + 1) * SQFT_PER_M2, ft2[f][1])

    def test_boundaries_and_repeated_switching(self):
        for field, unit, value in self.CASES:
            with self.subTest(field=field, unit=unit, value=value):
                at = open_page("views/predictor.py", {"unit": "m2"} if unit == "m²" else None)
                area_input(at, field).set_value(value)
                run(at)
                exact = value * SQFT_PER_M2 if unit == "m²" else value
                column = "log_gross_sqft" if field == "Gross" else "log_land_sqft"
                price = estimate(at)
                other = "ft²" if unit == "m²" else "m²"
                for _ in range(3):   # there and back three times
                    set_unit(at, other)
                    shown = round(exact if other == "ft²" else exact / SQFT_PER_M2)
                    self.assertEqual(area_input(at, field).value, shown)
                    self.assertAlmostEqual(math.exp(model_input(at)[column]), exact, places=6)
                    self.assertEqual(estimate(at), price)
                    set_unit(at, unit)
                    self.assertEqual(area_input(at, field).value, value)
                    self.assertAlmostEqual(math.exp(model_input(at)[column]), exact, places=6)
                    self.assertEqual(estimate(at), price)


class ModelLabHistory(unittest.TestCase):
    """Bug 4: "Clear the list" must leave the list empty until the next explicit training."""

    def test_clear_the_list(self):
        at = open_page("views/lab.py", timeout=300)
        at.selectbox[0].set_value("Linear Regression (Ridge)")
        run(at)

        def train():
            next(b for b in at.button if b.label == "Train the model").click()
            run(at)

        def history_rows():
            tables = [d.value for d in at.dataframe if "Validation RMSE (log)" in d.value.columns]
            return len(tables[0]) if tables else 0

        train()
        at.toggle[0].set_value(False)   # log target off: a second, different model
        run(at)
        train()
        self.assertEqual(history_rows(), 2)

        next(b for b in at.button if b.label == "Clear the list").click()
        run(at)
        self.assertEqual(history_rows(), 0)
        self.assertTrue(any("Result on the validation set" in s.value for s in at.subheader))  # result still shown
        at.toggle[1].set_value(not at.toggle[1].value)   # another rerun without training
        run(at)
        self.assertEqual(history_rows(), 0)
        train()
        self.assertEqual(history_rows(), 1)


class EarlierFixesStillHold(unittest.TestCase):
    """Earlier fixes that the size changes must not break."""

    def test_empty_filter_link(self):
        at = open_page("views/dashboard.py", {"borough": "none", "tab": "map"})
        self.assertEqual(at.multiselect[0].value, [])
        self.assertTrue(any("Nothing selected" in b for b in bodies(at.main)))
        self.assertEqual(link(at).get("borough"), "none")

    def test_comparables_caption_follows_unknown_size(self):
        at = open_page("views/predictor.py")
        next(c for c in at.checkbox if c.label.startswith("Floor and land")).check()
        run(at)
        self.assertTrue(any(c.value.startswith("Comparables: same neighbourhood and home type. The size is unknown")
                            for c in at.caption))
        self.assertNotIn("floor_sqft", link(at))

    def test_ranges_use_cross_validation_errors(self):
        at = open_page("views/predictor.py")
        self.assertTrue(any(c.value.startswith("The ranges come from the model's cross-validation errors")
                            for c in at.caption))


if __name__ == "__main__":
    unittest.main()
