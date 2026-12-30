import pytest

import ramanchada2.misc.constants as rc2const


@pytest.mark.parametrize('bands, count, strongest', [
    (rc2const.PST_RS_dict, 11, 1001.4),
    (rc2const.APAP_RS_dict, 24, 1323.9),
])
def test_reference_bands_are_sorted_and_relative_to_the_strongest(bands, count, strongest):
    assert len(bands) == count
    assert list(bands) == sorted(bands)
    assert max(bands, key=bands.get) == strongest and bands[strongest] == 100
