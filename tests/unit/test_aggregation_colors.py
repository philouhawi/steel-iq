from steelo.utilities.plotting import region2colours, tech2colours
from steelo.utilities.steeliq_plotter import _assign_aggregation_colors, _order_legend_categories


def test_known_region_categories_reuse_region_colors():
    result = _assign_aggregation_colors(["China", "Europe"], known_palette=region2colours)

    assert result["China"] == region2colours["China"]
    assert result["Europe"] == region2colours["Europe"]


def test_known_technology_categories_reuse_tech_colors():
    result = _assign_aggregation_colors(["BF", "EAF"], known_palette=tech2colours)

    assert result["BF"] == tech2colours["BF"]
    assert result["EAF"] == tech2colours["EAF"]


def test_unknown_categories_get_distinct_deterministic_colors():
    categories = ["CHN", "DEU", "USA"]

    result_1 = _assign_aggregation_colors(categories)
    result_2 = _assign_aggregation_colors(categories)

    assert result_1 == result_2
    assert len(set(result_1.values())) == 3
    assert set(result_1.keys()) == set(categories)


def test_mixed_known_and_unknown_categories():
    result = _assign_aggregation_colors(["China", "DEU"], known_palette=region2colours)

    assert result["China"] == region2colours["China"]
    assert result["DEU"] not in region2colours.values()


def test_large_category_count_uses_hsv_tier_and_stays_distinct():
    categories = [f"C{i:03d}" for i in range(50)]

    result = _assign_aggregation_colors(categories)

    assert len(result) == 50
    assert len(set(result.values())) == 50


def test_order_legend_categories_preserves_known_palette_order_then_appends_unknown_sorted():
    known = {"China": "#DE2910", "Europe": "#003399"}
    present = {"Europe", "China", "ZZZ_unknown", "AAA_unknown"}

    ordered = _order_legend_categories(present, known)

    assert ordered == ["China", "Europe", "AAA_unknown", "ZZZ_unknown"]


def test_order_legend_categories_with_no_known_palette_sorts_everything():
    present = {"DEU", "USA", "CHN"}

    ordered = _order_legend_categories(present, None)

    assert ordered == ["CHN", "DEU", "USA"]
