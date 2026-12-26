import numpy as np
import pytest

import ramanchada2 as rc2
from ramanchada2.io.experimental.rc1_parser.txt_format_readers import readTXT

SHIFT = 80 + 1.55 * np.arange(1960)
BAND = 5000 * np.exp(-(((SHIFT - 1085.9) / 5) ** 2))


@pytest.mark.parametrize("offset", [-40, 0, 300])
def test_columns_found_above_rows_of_unused_pixels(tmp_path, offset):
    """ENLIGHTEN files: the column names are not directly above the data (issue #257)."""
    lines = ["ENLIGHTEN Version,4.1.16", "", "Pixel,Wavelength,Wavenumber,Processed", "0,784.94,-4.12,NA"]
    lines += [
        f"{i + 40},{1e7 / (1e7 / 785 - x):.2f},{x:.2f},{y:.2f}" for i, (x, y) in enumerate(zip(SHIFT, BAND + offset))
    ]
    path = tmp_path / "calcite.csv"
    path.write_text("\n".join(lines) + "\n")
    spe = rc2.spectrum.from_local_file(str(path))
    assert spe.x[np.argmax(spe.y)] == pytest.approx(1085.9, abs=1)
    assert spe.y.min() == pytest.approx(offset, abs=0.01)


def test_shift_and_subtracted_columns_are_preferred(tmp_path):
    lines = ["Pixel;Wavenumber;Raman Shift;Processed;Dark Subtracted #1"]
    lines += [f"{i};{12000 - x:.2f};{x:.2f};{i % 7:.2f};{y:.2f}" for i, (x, y) in enumerate(zip(SHIFT, BAND))]
    path = tmp_path / "spectrum.txt"
    path.write_text("\n".join(lines) + "\n")
    x, y, _ = readTXT(str(path))
    assert x[np.argmax(y)] == pytest.approx(1085.9, abs=1)


def test_intensity_with_negative_mean_and_no_column_names(tmp_path):
    lines = ["no column names here"]
    lines += [f"{i},{x:.2f},{y:.2f}" for i, (x, y) in enumerate(zip(SHIFT, BAND - 40))]
    path = tmp_path / "spectrum.txt"
    path.write_text("\n".join(lines) + "\n")
    x, y, _ = readTXT(str(path))
    assert x[np.argmax(y)] == pytest.approx(1085.9, abs=1)
