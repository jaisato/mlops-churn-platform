"""Los lockfiles respetan los rangos que declaran requirements*.txt.

Dependabot sube los suelos de requirements*.txt pero no regenera los lockfiles, y la CI y la
imagen instalan desde estos: con `pydantic>=2.14.2` declarado, los dos locks seguian en
2.14.1 (y mutmut/mypy por debajo de su suelo en el de desarrollo), asi que el verde de la CI
no probaba lo declarado. Este test lo detecta sin red; `make lock` lo arregla.

Los suelos del stack cientifico llevan marcadores de Python: numpy 2.5+, scipy 1.18+ y
scikit-learn 1.10+ no tienen wheels para 3.11. Cada pin del lock se contrasta solo con el
rango cuyo marcador aplica al mismo interprete.
"""

from pathlib import Path

import pytest
from packaging.markers import Marker, default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO = Path(__file__).resolve().parents[1]
PAIRS = [
    ("requirements.txt", "requirements.lock"),
    ("requirements-dev.txt", "requirements-dev.lock"),
]
# Interpretes de la CI; el lock universal parte de 3.11 y sube de serie en 3.12.
PYTHON_VERSIONS = ("3.11", "3.12", "3.13")


def declared_requirements(path: Path) -> list[Requirement]:
    """Requisitos de un requirements*.txt, siguiendo los `-r` (comentarios y vacias fuera)."""
    requirements: list[Requirement] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r"):
            requirements += declared_requirements(path.parent / line[2:].strip())
            continue
        requirements.append(Requirement(line))
    return requirements


def locked_pins(path: Path) -> dict[str, list[tuple[str, Marker | None]]]:
    """Pines por paquete, con el marcador de entorno si `--universal` parte la resolucion."""
    pins: dict[str, list[tuple[str, Marker | None]]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith((" ", "#")):
            continue
        requirement, _, marker_text = raw.partition(";")
        name, _, version = requirement.strip().partition("==")
        marker = Marker(marker_text.strip()) if marker_text.strip() else None
        pins.setdefault(canonicalize_name(name), []).append((version.strip(), marker))
    return pins


def locked_versions(path: Path) -> dict[str, list[str]]:
    """Versiones fijadas por paquete; `--universal` puede fijar varias con marcadores distintos."""
    return {name: [version for version, _ in pins] for name, pins in locked_pins(path).items()}


def marker_environment(python_version: str) -> dict[str, str]:
    env = default_environment()
    env["python_version"] = python_version
    env["python_full_version"] = f"{python_version}.0"
    return env


def marker_applies(marker: Marker | None, python_version: str) -> bool:
    if marker is None:
        return True
    return bool(marker.evaluate(marker_environment(python_version)))


@pytest.mark.parametrize(("declared", "lock"), PAIRS)
def test_lockfile_cumple_los_rangos_declarados(declared, lock):
    pins = locked_pins(REPO / lock)
    problems = []
    for requirement in declared_requirements(REPO / declared):
        package_pins = pins.get(canonicalize_name(requirement.name))
        if not package_pins:
            problems.append(f"{requirement.name} no esta en {lock}")
            continue
        matched = False
        for python_version in PYTHON_VERSIONS:
            if not marker_applies(requirement.marker, python_version):
                continue
            applicable = [
                version
                for version, marker in package_pins
                if marker_applies(marker, python_version)
            ]
            if not applicable:
                problems.append(
                    f"{requirement.name} no tiene pin en {lock} para Python {python_version}"
                )
                continue
            matched = True
            problems += [
                (
                    f"{requirement.name}=={version} no cumple '{requirement}' "
                    f"en Python {python_version}"
                )
                for version in applicable
                if not requirement.specifier.contains(version, prereleases=True)
            ]
        if not matched and not any(p.startswith(f"{requirement.name} no ") for p in problems):
            problems.append(f"{requirement.name} no aplica a Python {', '.join(PYTHON_VERSIONS)}")
    assert not problems, (
        f"{lock} desfasado respecto a {declared}; regeneralo con `make lock`: {problems}"
    )


def test_el_parser_detecta_un_pin_por_debajo_del_suelo(tmp_path):
    (tmp_path / "base.txt").write_text("pydantic>=2.14.2,<3.0  # comentario\n", encoding="utf-8")
    (tmp_path / "dev.txt").write_text("-r base.txt\npytest>=9.2.0\n", encoding="utf-8")
    (tmp_path / "dev.lock").write_text(
        "# cabecera\npydantic==2.14.1\n    # via -r base.txt\npytest==9.2.0\n"
        "numpy==2.4.6 ; python_full_version < '3.12'\n"
        "numpy==2.5.3 ; python_full_version >= '3.12'\n",
        encoding="utf-8",
    )
    requirements = {r.name: r for r in declared_requirements(tmp_path / "dev.txt")}
    pins = locked_versions(tmp_path / "dev.lock")
    assert pins["numpy"] == ["2.4.6", "2.5.3"]
    assert not requirements["pydantic"].specifier.contains(pins["pydantic"][0])
    assert requirements["pytest"].specifier.contains(pins["pytest"][0])


def test_los_marcadores_separan_el_suelo_por_interprete(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        'numpy>=2.4.6,<2.5 ; python_version < "3.12"\n'
        'numpy>=2.6.0,<3.0 ; python_version >= "3.12"\n',
        encoding="utf-8",
    )
    (tmp_path / "requirements.lock").write_text(
        "numpy==2.4.6 ; python_full_version < '3.12'\n"
        "numpy==2.6.0 ; python_full_version >= '3.12'\n",
        encoding="utf-8",
    )
    requirements = declared_requirements(tmp_path / "requirements.txt")
    pins = locked_pins(tmp_path / "requirements.lock")["numpy"]
    by_python = {
        python_version: [
            version for version, marker in pins if marker_applies(marker, python_version)
        ]
        for python_version in PYTHON_VERSIONS
    }
    assert by_python["3.11"] == ["2.4.6"]
    assert by_python["3.12"] == ["2.6.0"]
    assert requirements[0].specifier.contains("2.4.6")
    assert not requirements[1].specifier.contains("2.4.6")
    assert marker_applies(requirements[0].marker, "3.11")
    assert not marker_applies(requirements[0].marker, "3.12")
