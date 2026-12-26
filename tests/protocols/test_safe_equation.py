"""Equations from calibration files must be computed, never executed as Python code."""
import json

import numpy as np
import pytest

from ramanchada2.protocols.calibration.calibration_model import CalibrationModel
from ramanchada2.protocols.calibration.interpolators import ParametricModel
from ramanchada2.protocols.calibration.safe_equation import evaluate_equation, parse_params
from ramanchada2.protocols.calibration.ycalibration import (
    CertificatesDict,
    YCalibrationCertificate,
    YCalibrationComponent,
)
from ramanchada2.spectrum import Spectrum

CERTIFICATES = [
    (wl, key) for wl, certs in CertificatesDict().config_certs.items() for key in certs
]


def test_all_bundled_certificates_are_accepted():
    # load_certificates() only logs the certificates it rejects
    assert len(CERTIFICATES) == 8


@pytest.mark.parametrize("wl,key", CERTIFICATES)
def test_bundled_certificates_give_the_same_values_as_python(wl, key):
    cert = CertificatesDict.load(wl, key)
    x = np.linspace(*(cert.raman_shift or (200, 3500)), 500)
    variables = {name: float(value) for name, value in
                 (param.split("=") for param in cert.params.replace(" ", "").split(","))}
    expected = eval(cert.equation, {"np": np}, {**variables, "x": x})  # trusted: packaged with ramanchada2
    np.testing.assert_allclose(cert.Y(x), expected, rtol=1e-14)
    np.testing.assert_allclose(cert.model_function()(x, *cert.param_values), expected, rtol=1e-14)
    assert np.isclose(cert.Y(x[3]), expected[3], rtol=1e-14)


def test_supported_expressions():
    assert evaluate_equation(" -(a + 2) * +x ** 2 / 4 ", {"a": 1.0, "x": 2.0}) == -3
    assert evaluate_equation("np.power(np.sqrt(x), 2) + np.pi", {"x": 4.0}) == pytest.approx(4 + np.pi)
    assert parse_params("A0 = -1.5e-02,A1=1/4, b = 3") == {"A0": -1.5e-2, "A1": 0.25, "b": 3}


@pytest.mark.parametrize("equation", [
    "__import__('os').system('true')",
    "np.load('file.npy', allow_pickle=True)",
    "np.exp.__class__",
    "np.exp(x, out=x)",
    "np.exp(x, x)",
    "np.exp",
    "().__class__.__base__.__subclasses__()",
    "(lambda: x)()",
    "[x for x in (1, 2)]",
    "x[0]",
    "x.tofile('out')",
    "x if x else 1",
    "'a' * 9",
    "True",
    "1j",
    "unknown + x",
    "x = 1",
    "x +",
    "",
    "1" + "0" * 400,
    "-" * 1500 + "x",
    "x" + " + x" * 1000,
])
def test_anything_else_is_rejected(equation):
    with pytest.raises(ValueError):
        evaluate_equation(equation, {"x": np.arange(3.0)})
    with pytest.raises(ValueError):
        ParametricModel(equation, [], [])


def test_huge_powers_do_not_hang():
    with pytest.raises(OverflowError):
        evaluate_equation("9**9**9**9", {})


@pytest.fixture
def calibration():
    cert = CertificatesDict.load(785, "NIST785_SRM2241")
    x = np.linspace(200, 3500, 200)
    model = CalibrationModel(785)
    model.components.append(YCalibrationComponent(785, Spectrum(x=x, y=cert.Y(x)), cert))
    return model.to_dict()


def _apply(data, path):
    path.write_text(json.dumps(data), encoding="utf-8")
    x = np.linspace(300, 3000, 400)
    calmodel = CalibrationModel.from_file(str(path))
    return calmodel.apply_calibration_x(Spectrum(x=x, y=np.ones_like(x)), spe_units="cm-1")


def test_untampered_file_still_applies(calibration, tmp_path):
    out = _apply(calibration, tmp_path / "model.json")
    assert len(out.x) == 400
    assert np.all(np.isfinite(out.y))


@pytest.mark.parametrize("block,field", [
    ("model", "equation"), ("certificate", "equation"), ("certificate", "params"),
])
def test_code_in_a_calibration_file_is_not_executed(calibration, tmp_path, block, field):
    """https://github.com/h2020charisma/ramanchada2/issues/254"""
    marker = tmp_path / "executed"
    code = f"__import__('pathlib').Path({str(marker)!r}).write_text('') * 0 + "
    target = calibration["components"][0][block]
    if field == "params":
        target[field] = target[field].replace("= ", "= " + code, 1)
    else:
        target[field] = code + target[field]
    with pytest.raises(ValueError):
        _apply(calibration, tmp_path / "model.json")
    assert not marker.exists()


def test_equation_changed_after_construction_is_not_executed(tmp_path):
    marker = tmp_path / "executed"
    code = f"__import__('pathlib').Path({str(marker)!r}).write_text('') * 0 + x"
    model = ParametricModel("x", [], [])
    model.equation = code
    cert = YCalibrationCertificate(id="c", wavelength=785, params="A0 = 1", equation="A0 * x")
    cert.equation = code
    for call in (model, cert.Y):
        with pytest.raises(ValueError):
            call(np.arange(3.0))
    assert not marker.exists()
