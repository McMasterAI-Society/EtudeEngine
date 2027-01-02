import pytest

from research.src.assessment.difficulty.catalog.matching import (
    _first_initial,
    normalize_composer,
    normalize_title,
)


@pytest.mark.parametrize(
    ("majeppa", "psy"),
    [
        ("Frederic Chopin", "Chopin F."),
        ("Johann Sebastian Bach", "Bach J.S."),
        ("Ludwig van Beethoven", "Beethoven L."),
        ("Gabriel Fauré", "Faure G."),
        ("Czerny", "Czerny C."),
        ("Johann Strauss II", "Strauss J."),
        ("Manuel de Falla", "Falla M. de"),
        ("Ralph Vaughan Williams", "Vaughan Williams R."),
    ],
)
def test_normalize_composer_matches_across_sources(majeppa: str, psy: str) -> None:
    assert normalize_composer(majeppa) == normalize_composer(psy)


@pytest.mark.parametrize(
    ("majeppa", "psy", "expected_key"),
    [
        ("12 Etudes, Op. 10 - No. 1 in C Major Waterfall", "Etude in C major Op 10 No 1", "op10 no1"),
        ("Nocturne No.18 in E, Op.62 No.2", "Nocturne in E major Op 62 No 2", "op62 no2"),
        ("Piano Sonata No. 30 in E Major, Op. 109 - I. Vivace", "Sonata No 30 in E major Op 109", "op109 no30"),
        ("Prelude In B Major Op32 No11", "Prelude in B major No 11 from 13 preludes Op 32", "op32 no11"),
        ("Invention-No.4-BWV-775", "Invention No 4 in D minor BWV 775", "bwv775 no4"),
        ("sonata in d minor k213", "Sonata in D minor L 108 K 213", "k213"),
        ("Bagatelles Woo 59 No 25 Für Elise", "Bagatelle in A minor WoO 59 No 25", "woo59 no25"),
        ("Scherzo No. 1 in B Minor, Op. 20, B. 65", "Scherzo No 1 in B minor Op 20", "op20 no1"),
        ("Sonata in C minor Hob XVI36", "Sonata in C minor Hob. XVI:36 - mvt 2", "hobxvi36"),
        ("River Flows In You", "River Flows in You", "river flows in you"),
    ],
)
def test_normalize_title_matches_across_sources(
    majeppa: str, psy: str, expected_key: str
) -> None:
    assert normalize_title(majeppa) == expected_key
    assert normalize_title(psy) == expected_key


def test_normalize_title_set_and_initials() -> None:
    assert normalize_title("Davidsbundlertanze Op 6 Nos 1 - 6") == "op6"
    assert _first_initial("Robert Schumann") == "r"
    assert _first_initial("Schumann R.") == "r"