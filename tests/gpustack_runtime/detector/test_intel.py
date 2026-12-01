from __future__ import annotations as __future_annotations__

import json

from gpustack_runtime.detector import ManufacturerEnum, intel


def _fake_xpu_smi(*args):
    if args == ("discovery", "-j"):
        return json.dumps(
            {
                "device_list": [
                    {
                        "device_id": 0,
                        "device_name": "Arc",
                        "device_type": "GPU",
                        "device_function_type": "physical",
                        "pci_bdf_address": "0000:2b:00.0",
                        "pci_device_id": "0xe211",
                    },
                    {
                        "device_id": 1,
                        "device_name": "Arc VF",
                        "device_type": "GPU",
                        "device_function_type": "virtual",
                        "pci_bdf_address": "0000:2b:00.1",
                        "pci_device_id": "0xe211",
                    },
                ],
            },
        )
    if args[0] == "discovery":
        return json.dumps(
            {"memory_physical_size_byte": "1048576", "driver_version": "d"},
        )
    return (
        "Timestamp, DeviceId, Average % utilization of all GPU Engines, "
        "GPU Power (W), GPU Memory Used (MiB)\n"
        "03:00:33.934, 0, 50.00, 10.0, 2.0\n"
    )


def test_bdf_to_cdi_uid():
    assert intel.bdf_to_cdi_uid("0000:2b:00.0", "0xe211") == "0000-2b-00-0-0xe211"


def test_collect_from_xpu_smi(monkeypatch):
    monkeypatch.setattr(intel, "_run_xpu_smi", _fake_xpu_smi)
    cards = intel.collect_from_xpu_smi()
    assert list(cards) == ["0000:2b:00.0"]  # the virtual function is skipped
    card = cards["0000:2b:00.0"]
    assert card["uid"] == "0000-2b-00-0-0xe211"
    assert card["mem_total"] == 1048576
    assert card["mem_used"] == 2 * 1024 * 1024
    assert card["util"] == 0.5
    assert card["power"] == 10.0


def test_detect(monkeypatch):
    # Pin the xpu-smi path: on a host with Level Zero and an Intel GPU,
    # `collect_cards` would otherwise return the real device from pyzes.
    monkeypatch.setattr(intel, "collect_from_pyzes", lambda usage=True: {})
    monkeypatch.setattr(intel, "_run_xpu_smi", _fake_xpu_smi)
    monkeypatch.setattr(intel.shutil, "which", lambda _: "/usr/bin/xpu-smi")
    intel.IntelDetector.is_supported.cache_clear()
    det = intel.IntelDetector()
    devs = det.detect(usage=True)
    intel.IntelDetector.is_supported.cache_clear()
    assert len(devs) == 1
    dev = devs[0]
    assert dev.manufacturer == ManufacturerEnum.INTEL
    assert dev.uuid == "0000-2b-00-0-0xe211"
    assert dev.memory == 1
    assert dev.memory_used == 2
    assert dev.appendix["pci_bdf"] == "0000:2b:00.0"


def _fake_xpu_smi_v2(*args):
    # Captured from xpu-smi 2.1 inside a container with two cards injected.
    if args == ("discovery", "-j"):
        return json.dumps(
            {
                "device_list": [
                    {
                        "device_id": 0,
                        "device_name": "Intel(R) Arc(TM) Pro B60 Graphics",
                        "device_type": "Discrete GPU",
                        "device_function_type": "physical",
                        "pci_bdf_address": "0000:00:00.0",
                        "pci_device_id": "0xe211",
                        "uuid": "00000000-0000-003c-0000-0000e2118086",
                    },
                    {
                        "device_id": 1,
                        "device_name": "Intel(R) Arc(TM) Pro B60 Graphics",
                        "device_type": "Discrete GPU",
                        "device_function_type": "physical",
                        "pci_bdf_address": "0000:00:00.0",
                        "pci_device_id": "0xe211",
                        "uuid": "00000000-0000-0040-0000-0000e2118086",
                    },
                    {  # phantom entry
                        "device_id": 2,
                        "pci_bdf_address": "\x1e",
                        "pci_device_id": "",
                        "uuid": "",
                    },
                ],
            },
        )
    if args[0] == "discovery":
        return json.dumps({"memory_physical_size_byte": 25669140480})
    if "--metrics" in args:
        return (
            "Timestamp, DeviceId, utilization.memory (%), memory.total (MiB), "
            "memory.used (MiB), utilization.gpu (%), power.draw (W), "
            "temperature.gpu (C)\n"
            "04:21:47.893, 0, 43.49, 24480, 10646.5, N/A, 41.72, 25.00\n"
            "04:21:47.893, 1, 0.17, 24480, 41.0, N/A, 42.02, 27.00\n"
        )
    raise AssertionError(args)


def test_collect_from_xpu_smi_v2(monkeypatch):
    monkeypatch.setattr(intel, "_run_xpu_smi", _fake_xpu_smi_v2)
    cards = intel.collect_from_xpu_smi()
    assert sorted(c["uid"] for c in cards.values()) == [
        "0000-3c-00-0-0xe211",
        "0000-40-00-0-0xe211",
    ]
    card = cards["0000:3c:00.0"]
    assert card["mem_used"] == 10646.5 * 1024 * 1024
    assert card["power"] == 41.72
    assert card["temp"] == 25.0


def test_counters_rates():
    from gpustack_runtime.detector.intel import _counters_rates

    prev = {"active": (1_000, 10_000), "energy": (5_000_000, 1_000_000)}
    cur = {"active": (1_500, 11_000), "energy": (65_000_000, 2_000_000)}
    rates = _counters_rates(prev, cur)
    assert rates["util"] == 0.5
    assert rates["power"] == 60.0  # 60 J over 1 s
    # Counter wrap / missing samples are ignored rather than reported as 0.
    assert _counters_rates({}, cur) == {}
    assert "util" not in _counters_rates(cur, prev)


def test_collect_cards_falls_back_to_xpu_smi(monkeypatch):
    from gpustack_runtime.detector import intel

    def boom(usage=True):
        raise OSError("libze_loader.so.1: cannot open shared object file")

    monkeypatch.setattr(intel, "collect_from_pyzes", boom)
    monkeypatch.setattr(intel.shutil, "which", lambda _: "/usr/bin/xpu-smi")
    monkeypatch.setattr(intel, "collect_from_xpu_smi", lambda: {"0000:2b:00.0": {}})
    assert intel.collect_cards() == {"0000:2b:00.0": {}}

    monkeypatch.setattr(intel.shutil, "which", lambda _: None)
    assert intel.collect_cards() == {}


def _intel_devices():
    from gpustack_runtime.detector import Device

    return [
        Device(
            manufacturer=ManufacturerEnum.INTEL,
            index=i,
            name="Arc",
            uuid=f"0000-{bus}-00-0-0xe211",
            appendix={"pci_bdf": f"0000:{bus}:00.0", "card_id": c, "renderd_id": r},
        )
        for i, (bus, c, r) in enumerate([("2b", 0, 128), ("2f", 1, 129)])
    ]


def test_cdi_generator(monkeypatch):
    from gpustack_runtime.deployer.cdi import intel as cdi_intel
    from gpustack_runtime.deployer.cdi.__types__ import ConfigDeviceNode

    monkeypatch.setattr(
        cdi_intel,
        "manufacturer_to_cdi_kind",
        lambda _: "intel.com/gpu",
    )
    monkeypatch.setattr(
        cdi_intel,
        "device_to_cdi_device_node",
        lambda path, **_: ConfigDeviceNode(path=path, type_="c"),
    )
    config = cdi_intel.IntelGenerator().generate(_intel_devices())
    assert config.kind == "intel.com/gpu"
    by_name = {d.name: d for d in config.devices}
    # Addressable by index, by uuid (= Intel CDI name) and as "all".
    assert set(by_name) == {
        "0",
        "1",
        "0000-2b-00-0-0xe211",
        "0000-2f-00-0-0xe211",
        "all",
    }
    paths = [
        n.path for n in by_name["0000-2f-00-0-0xe211"].container_edits.device_nodes
    ]
    assert paths == ["/dev/dri/card1", "/dev/dri/renderD129"]
    assert len(by_name["all"].container_edits.device_nodes) == 4
    # No vendor runtime env is injected: Intel has no container runtime.
    assert not config.container_edits or not config.container_edits.env


def test_cdi_generator_skips_devices_without_nodes(monkeypatch, caplog):
    from gpustack_runtime.deployer.cdi import intel as cdi_intel

    monkeypatch.setattr(
        cdi_intel,
        "manufacturer_to_cdi_kind",
        lambda _: "intel.com/gpu",
    )
    monkeypatch.setattr(cdi_intel, "device_to_cdi_device_node", lambda *a, **k: None)
    with caplog.at_level("WARNING"):
        assert cdi_intel.IntelGenerator().generate(_intel_devices()) is None
    assert "No Intel CDI devices generated" in caplog.text


def test_cdi_generator_keeps_renderd_when_card_missing(monkeypatch):
    from gpustack_runtime.deployer.cdi import intel as cdi_intel
    from gpustack_runtime.deployer.cdi.__types__ import ConfigDeviceNode

    monkeypatch.setattr(
        cdi_intel,
        "manufacturer_to_cdi_kind",
        lambda _: "intel.com/gpu",
    )
    monkeypatch.setattr(
        cdi_intel,
        "device_to_cdi_device_node",
        lambda path, **_: (
            None
            if "/dev/dri/card" in path
            else ConfigDeviceNode(path=path, type_="c")
        ),
    )
    config = cdi_intel.IntelGenerator().generate(_intel_devices())
    assert config is not None
    by_name = {d.name: d for d in config.devices}
    assert [n.path for n in by_name["0"].container_edits.device_nodes] == [
        "/dev/dri/renderD128",
    ]
    assert [n.path for n in by_name["1"].container_edits.device_nodes] == [
        "/dev/dri/renderD129",
    ]


class _FakeStruct:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _fake_zes(monkeypatch, *, vendor=0x8086, flags=0, addr=(0, 0x2B, 0, 0)):
    from types import SimpleNamespace

    from gpustack_runtime.detector import intel

    uuid_id = bytes([0] * 8 + [0x2B] + [0] * 7)
    core = SimpleNamespace(
        vendorId=vendor,
        flags=flags,
        deviceId=0xE211,
        uuid=SimpleNamespace(id=uuid_id),
        name=b"core-name\0",
    )
    props = SimpleNamespace(
        core=core,
        modelName=b"Arc Pro B60\0",
        vendorName=b"Intel\0",
        driverVersion=b"1.2\0",
    )
    a = SimpleNamespace(domain=0, bus=addr[1], device=addr[2], function=addr[3])
    pci = SimpleNamespace(address=a)

    def get_props(_dev, ref):
        ref.target.__dict__.update(props.__dict__)
        return 0

    def get_pci(_dev, ref):
        ref.target.address = pci.address
        return 0

    fake = SimpleNamespace(
        zes_device_properties_t=lambda: _FakeStruct(),
        zes_pci_properties_t=lambda: _FakeStruct(),
        ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES=1,
        ZES_STRUCTURE_TYPE_PCI_PROPERTIES=2,
        ZE_RESULT_SUCCESS=0,
        byref=lambda o: SimpleNamespace(target=o),
        zesDeviceGetProperties=get_props,
        zesDevicePciGetProperties=get_pci,
    )
    monkeypatch.setattr(intel, "pyzes", fake)
    return intel


def test_zes_identity_uses_pci_address(monkeypatch):
    intel = _fake_zes(monkeypatch)
    ident = intel._zes_identity(object())
    assert ident["bdf"] == "0000:2b:00.0"
    assert ident["uid"] == "0000-2b-00-0-0xe211"
    assert ident["name"] == "Arc Pro B60"


def test_zes_identity_falls_back_to_uuid_bus(monkeypatch):
    # Without /dev/dri/by-path Level Zero reports 0000:00:00.0.
    intel = _fake_zes(monkeypatch, addr=(0, 0, 0, 0))
    assert intel._zes_identity(object())["bdf"] == "0000:2b:00.0"


def test_zes_identity_skips_foreign_vendor_and_subdevice(monkeypatch):
    intel = _fake_zes(monkeypatch, vendor=0x10DE)
    assert intel._zes_identity(object()) is None
    intel = _fake_zes(monkeypatch, flags=0x2)
    assert intel._zes_identity(object()) is None


def test_collect_from_pyzes_reuses_rates_on_short_interval(monkeypatch):
    monkeypatch.setattr(intel, "_PREV_SAMPLES", {})
    monkeypatch.setattr(intel, "_PREV_RATES", {})
    monkeypatch.setattr(intel, "_FIRST_SAMPLE_WAIT", 0)
    monkeypatch.setattr(intel, "_zes_devices", lambda: [object()])
    monkeypatch.setattr(
        intel,
        "_zes_identity",
        lambda _: {"bdf": "0000:2b:00.0", "uid": "0000-2b-00-0-0xe211", "name": "Arc"},
    )
    monkeypatch.setattr(intel, "_zes_memory", lambda _: (1024, 512))
    monkeypatch.setattr(intel, "_zes_temperature", lambda _: 40.0)

    samples = iter(
        [
            # First call: baseline + second sample after 100 ms -> util=0.5, power=60 W.
            {"active": (1_000, 100_000), "energy": (1_000_000, 100_000)},
            {"active": (51_000, 200_000), "energy": (7_000_000, 200_000)},
            # Back-to-back call 10 ms later (below 50 ms threshold): reuse previous rates.
            {"active": (61_000, 210_000), "energy": (8_000_000, 210_000)},
            # Next call 200 ms after the second sample: recompute rates cleanly.
            {"active": (101_000, 400_000), "energy": (15_000_000, 400_000)},
        ],
    )
    monkeypatch.setattr(intel, "_zes_counters", lambda _: next(samples))

    first = intel.collect_from_pyzes()["0000:2b:00.0"]
    assert first["util"] == 0.5
    assert first["power"] == 60.0

    too_soon = intel.collect_from_pyzes()["0000:2b:00.0"]
    assert too_soon["util"] == 0.5
    assert too_soon["power"] == 60.0

    later = intel.collect_from_pyzes()["0000:2b:00.0"]
    assert later["util"] == 0.25
    assert later["power"] == 40.0
