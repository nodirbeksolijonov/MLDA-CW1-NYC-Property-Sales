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
    """The row the model received (kept in session state; it is not shown on the page)."""
    return at.session_state["pred_model_row"].iloc[0]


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


class ModelLabMatchesNotebook(unittest.TestCase):
    """The lab must train on the notebook's split with the notebook's tuned settings. The split is made before the
    outlier rule (4a.6), so it has to be read from the saved file, not rebuilt from the cleaned homes."""

    COMPARISON = pd.read_csv(ROOT / "models" / "results" / "model_comparison.csv", index_col="model")
    NOTEBOOK_NAMES = {"Linear Regression (Ridge)": "Linear (Ridge)", "K-Nearest Neighbours": "KNN",
                      "Random Forest": "Random Forest", "Gradient Boosting": "Gradient Boosting"}

    def test_tuned_settings_match_the_grid_search(self):
        import ast
        source = (ROOT / "app" / "views" / "lab.py").read_text()
        tuned = ast.literal_eval(re.search(r"TUNED = (\{.*?\n\})", source, re.S).group(1))
        for lab_name, nb_name in self.NOTEBOOK_NAMES.items():
            best = ast.literal_eval(self.COMPARISON.loc[nb_name, "best params"])
            for key, value in tuned[lab_name].items():
                if key in best:   # n_estimators of the forest is fixed, not tuned
                    self.assertEqual(value, best[key], f"{lab_name}: {key}")

    def test_same_split_and_validation_score_as_the_notebook(self):
        at = open_page("views/lab.py", timeout=300)
        at.selectbox[0].set_value("Linear Regression (Ridge)")
        run(at)
        counts = HOMES["split"].value_counts()
        self.assertTrue(any(f"trained on the {counts['train']:,} training sales and scored on the "
                            f"{counts['validation']:,} validation sales" in c.value for c in at.caption))
        next(b for b in at.button if b.label == "Train the model").click()
        run(at)
        shown = next(d.value for d in at.dataframe if "Validation RMSE (log)" in d.value.columns)
        self.assertAlmostEqual(shown["Validation RMSE (log)"].iloc[0],
                               self.COMPARISON.loc["Linear (Ridge)", "val RMSE (log)"], places=6)


class SensitivityCoversTheWholeTestPartition(unittest.TestCase):
    """The notebook's sensitivity check scores the frozen final model on the original test partition (made before
    the outlier rule): every original test sale exactly once, split into retained and excluded sales."""

    RESULTS = ROOT / "models" / "results"

    def setUp(self):
        self.split = pd.read_csv(self.RESULTS / "split_before_outlier_rule.csv", index_col="row_id")
        self.all_test = pd.read_csv(self.RESULTS / "test_predictions_all.csv", index_col="row_id")
        self.summary = pd.read_csv(self.RESULTS / "test_sensitivity.csv", index_col="population")

    def test_every_original_test_row_exactly_once(self):
        self.assertTrue(self.split.index.is_unique)
        self.assertTrue(self.all_test.index.is_unique)
        original_test = set(self.split.index[self.split["split"] == "test"])
        self.assertEqual(set(self.all_test.index), original_test)
        self.assertEqual(len(self.all_test), len(original_test))
        # retained = the test sales in the cleaned data; excluded = the test sales the outlier rule removed
        homes = HOMES.set_index("row_id")
        retained = set(self.all_test.index[self.all_test["population"] == "retained"])
        excluded = set(self.all_test.index[self.all_test["population"] == "excluded"])
        self.assertEqual(retained, set(homes.index[homes["split"] == "test"]))
        self.assertEqual(excluded, set(self.split.index[(self.split["split"] == "test")
                                                        & self.split["removed_by_outlier_rule"]]))
        self.assertFalse(excluded & set(homes.index))
        # the split before the rule covers every cleaned home with the same split, plus the removed homes
        kept = self.split[~self.split["removed_by_outlier_rule"]]
        self.assertEqual(set(kept.index), set(homes.index))
        self.assertTrue((kept["split"] == homes.loc[kept.index, "split"]).all())

    def test_same_frozen_model_and_consistent_counts(self):
        main = pd.read_csv(self.RESULTS / "test_predictions.csv", index_col="row_id")
        retained = self.all_test[self.all_test["population"] == "retained"]
        self.assertEqual(set(retained.index), set(main.index))
        diff = (retained["predicted"] - main.loc[retained.index, "predicted"]).abs().max()
        self.assertLess(diff, 0.01)   # the same model gives the same predictions for the retained sales
        counts = self.all_test["population"].value_counts()
        self.assertEqual(self.summary.loc["retained (main evaluation)", "sales"], counts["retained"])
        self.assertEqual(self.summary.loc["excluded by the outlier rule", "sales"], counts["excluded"])
        self.assertEqual(self.summary.loc["all test sales", "sales"], len(self.all_test))

    def test_headlines_use_all_test_sales(self):
        """The general performance figures are those on all original test sales (read from the results file),
        with the retained-sales figure alongside."""
        every, retained = self.summary.loc["all test sales"], self.summary.loc["retained (main evaluation)"]
        self.assertEqual(every["sales"], len(self.all_test))
        perf = open_page("views/performance.py")
        metric = next(m for m in perf.metric if m.label == "Median error (test)")
        self.assertEqual(metric.value, f"{every['Median APE']:.1%}")
        self.assertIn(f"{retained['Median APE']:.1%}", metric.help)
        self.assertTrue(any(c.value.startswith(f"All {len(self.all_test):,} sales of the test set") for c in perf.caption))
        groups = next(d.value for d in perf.dataframe if "Test sales" in d.value.columns)
        self.assertEqual(list(groups["Sales"]), [every["sales"], retained["sales"],
                                                 self.summary.loc["excluded by the outlier rule", "sales"]])
        home = open_page("views/home.py")
        self.assertEqual(next(m for m in home.metric if m.label == "Typical prediction error").value,
                         f"{every['Median APE']:.1%}")


    def test_grouped_check_exported_and_shown(self):
        """The property-grouped check covers both splits, and the app quotes its figure from the results file."""
        grouped = pd.read_csv(self.RESULTS / "grouped_split_check.csv", index_col="evaluation")
        self.assertEqual(grouped.loc["original split: all test sales", "sales"], len(self.all_test))
        held_out = grouped.loc["property-grouped: all held-out sales"]
        self.assertGreater(held_out["sales"], 2_000)
        perf = open_page("views/performance.py")
        self.assertTrue(any(f"{held_out['Median APE']:.1%} on all" in m.value for m in perf.markdown))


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


class RangesPerBorough(unittest.TestCase):
    """The model is less accurate in some boroughs, so each borough's ranges come from its own CV errors."""

    RANGES = pd.read_csv(ROOT / "models" / "results" / "price_ranges.csv", index_col="borough")

    @staticmethod
    def shown_ranges(at):
        """(low, high) of the 50% and 80% ranges on the estimate card, in dollars."""
        card = next(b for b in bodies(at.main) if 'class="estimate"' in b)

        def dollars(text):
            value = float(re.sub(r"[$,kM]", "", text))
            return value * (1e6 if text.endswith("M") else 1e3 if text.endswith("k") else 1)

        found = {}
        for label in ["target 50% of sales", "target 80% of sales"]:
            low, high = re.search(label + r"</span><b>([^<]+) – ([^<]+)</b>", card).groups()
            found[label] = dollars(low), dollars(high)
        return found

    def test_each_borough_uses_its_own_ranges(self):
        widths = {}
        for borough in ["Brooklyn", "Staten Island", "Manhattan"]:
            at = open_page("views/predictor.py", {"borough": borough})
            shown = self.shown_ranges(at)
            for label, column in [("target 50% of sales", "50% range"), ("target 80% of sales", "80% range")]:
                low, high = shown[label]
                # high / low of the shown range matches this borough's calibrated width (money() rounds to 3 digits)
                self.assertAlmostEqual(high / low, self.RANGES.loc[borough, f"{column} high end / low end"],
                                       delta=0.03, msg=f"{borough} {column}")
            widths[borough] = shown["target 80% of sales"][1] / shown["target 80% of sales"][0]
            caption = next(c.value for c in at.caption if c.value.startswith("The ranges come from"))
            self.assertIn(f"test sales in {borough}", caption)
            self.assertEqual("(few sales" in caption, borough == "Manhattan")
        self.assertLess(widths["Staten Island"], widths["Brooklyn"])
        self.assertLess(widths["Brooklyn"], widths["Manhattan"])


if __name__ == "__main__":
    unittest.main()
