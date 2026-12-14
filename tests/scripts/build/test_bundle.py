"""``scripts/build/bundle.py`` (D39): one release kit per platform, holding omnia-infer's wheel,
every member its manifest row pins (built by a module, found by sha256, or fetched by its url)
and a ``bundle.json``; written so its bytes depend on its members alone, with ``SHA256SUMS``."""

from __future__ import annotations

import json
import zipfile

import pytest

from scripts.build.bundle import KitBuilder, KitError, KitWriter
from tests.scripts.conftest import KV, WORKER, _sha, kit_manifest


def test_each_kit_holds_omnia_infers_wheel_its_members_and_a_bundle_json(tmp_path, built,
                                                                          package_wheel):
    kits = KitBuilder(kit_manifest(), built).build("1.1.0", package_wheel, tmp_path / "dist")

    assert [kit.name for kit in kits] == ["omnia-infer-1.1.0-linux-x86_64.zip",
                                          "omnia-infer-1.1.0-macos-arm64.zip"]
    with zipfile.ZipFile(kits[1]) as mac:
        assert mac.namelist() == ["bundle.json", "bin/worker",
                                  "wheels/omnia_ext_x-1.1.0-py3-none-any.whl",
                                  "wheels/omnia_infer-1.1.0-py3-none-any.whl"]
        assert mac.read("bin/worker") == WORKER
        assert mac.getinfo("bin/worker").external_attr >> 16 == 0o100755
        assert mac.getinfo("bundle.json").date_time == KitWriter.DATE
        index = json.loads(mac.read("bundle.json"))
    assert (index["name"], index["version"], index["platform"]) == ("omnia-infer", "1.1.0",
                                                                    "macos-arm64")
    assert {member["path"]: (member["size"], member["sha256"]) for member in index["members"]}[
        "bin/worker"] == (len(WORKER), _sha(WORKER))
    with zipfile.ZipFile(kits[0]) as linux:
        assert linux.namelist() == ["bundle.json", "wheels/omnia_infer-1.1.0-py3-none-any.whl"]
    sums = (tmp_path / "dist" / "SHA256SUMS").read_text().splitlines()
    assert sums == [f"{_sha(kit.read_bytes())}  {kit.name}" for kit in kits]


def test_a_kit_depends_on_its_members_alone(tmp_path, built, package_wheel):
    first = KitBuilder(kit_manifest(), built).build("1.1.0", package_wheel, tmp_path / "a")
    second = KitBuilder(kit_manifest(), built).build("1.1.0", package_wheel, tmp_path / "b")

    assert [kit.read_bytes() for kit in first] == [kit.read_bytes() for kit in second]


def test_a_member_no_module_built_is_refused(tmp_path, built, package_wheel):
    (built / "omnia_ext_x-1.1.0-py3-none-any.whl").write_bytes(b"PK a stale build")

    with pytest.raises(KitError, match="wheel:omnia-ext-x: no module's \\[release\\] bundle"):
        KitBuilder(kit_manifest(), built).build("1.1.0", package_wheel, tmp_path / "dist")


def test_a_member_published_elsewhere_is_fetched_by_its_url_and_verified(tmp_path, built,
                                                                          package_wheel):
    manifest = kit_manifest("https://files.example.org/omnia_infer_kv-0.1.0.whl")

    kits = KitBuilder(manifest, built, download=lambda url: KV).build(
        "1.1.0", package_wheel, tmp_path / "dist")
    with zipfile.ZipFile(kits[1]) as mac:
        assert mac.read("wheels/omnia_infer_kv-0.1.0-cp310-abi3-macosx_11_0_arm64.whl") == KV
    with pytest.raises(KitError, match="is not the pinned file"):
        KitBuilder(manifest, built, download=lambda url: b"other").build(
            "1.1.0", package_wheel, tmp_path / "dist2")


def test_the_wheel_must_be_the_kits_version_and_the_version_must_have_kits(tmp_path, built):
    other = tmp_path / "omnia_infer-1.0.0-py3-none-any.whl"
    other.write_bytes(b"PK")
    with pytest.raises(KitError, match="is not omnia-infer 1.1.0's wheel"):
        KitBuilder(kit_manifest(), built).build("1.1.0", other, tmp_path / "dist")
    with pytest.raises(KitError, match="no \\[\\[bundle\\]\\] row at 2.0.0"):
        KitBuilder(kit_manifest(), built).rows("2.0.0")
