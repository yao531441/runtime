from __future__ import annotations as __future_annotations__

import logging

from ...detector import (
    Devices,
    ManufacturerEnum,
    detect_devices,
    filter_devices_by_manufacturer,
)
from .__types__ import (
    Config,
    ConfigContainerEdits,
    ConfigDevice,
    Generator,
    manufacturer_to_cdi_kind,
)
from .__utils__ import device_to_cdi_device_node

logger = logging.getLogger(__name__)


class IntelGenerator(Generator):
    """
    CDI generator for Intel devices (i915/xe DRM nodes).

    Each device is exposed by index and by uuid; the uuid is the Intel CDI
    device name (`0000-2b-00-0-0xe211`), identical to the names produced by
    Intel's `intel-cdi-specs-generator` and the Intel GPU resource driver.
    """

    def __init__(self):
        super().__init__(ManufacturerEnum.INTEL)

    def generate(
        self,
        devices: Devices | None = None,
        include_all_devices: bool = True,
    ) -> Config | None:
        """
        Generate the CDI configuration for Intel devices.

        Args:
            devices:
                The detected devices.
                If None, all available devices are considered.
            include_all_devices:
                Whether to include a device entry that represents all Intel devices.

        Returns:
            The Config object, or None if not supported.

        """
        if devices is None:
            devices = detect_devices(manufacturer=self.manufacturer)
        else:
            devices = filter_devices_by_manufacturer(
                devices,
                manufacturer=self.manufacturer,
            )

        if not devices:
            return None

        kind = manufacturer_to_cdi_kind(self.manufacturer)
        if not kind:
            return None

        cdi_devices: list[ConfigDevice] = []

        all_device_nodes = []

        for dev in devices:
            if not dev:
                continue

            container_device_nodes = []

            card_id = dev.appendix.get("card_id")
            if card_id is not None:
                cdn = device_to_cdi_device_node(
                    path=f"/dev/dri/card{card_id}",
                )
                if cdn:
                    all_device_nodes.append(cdn)
                    container_device_nodes.append(cdn)
            renderd_id = dev.appendix.get("renderd_id")
            if renderd_id is not None:
                cdn = device_to_cdi_device_node(
                    path=f"/dev/dri/renderD{renderd_id}",
                )
                if cdn:
                    all_device_nodes.append(cdn)
                    container_device_nodes.append(cdn)

            if not container_device_nodes:
                logger.warning(
                    "Skipping Intel device %s (%s): no /dev/dri device nodes found (card_id=%s, renderd_id=%s)",
                    dev.index,
                    dev.uuid,
                    card_id,
                    renderd_id,
                )
                continue

            # Add specific container edits for each device.
            cdi_container_edits = ConfigContainerEdits(
                device_nodes=container_device_nodes,
            )
            cdi_devices.append(
                ConfigDevice(
                    name=str(dev.index),
                    container_edits=cdi_container_edits,
                ),
            )
            cdi_devices.append(
                ConfigDevice(
                    name=dev.uuid,
                    container_edits=cdi_container_edits,
                ),
            )

        if not cdi_devices:
            logger.warning(
                "No Intel CDI devices generated for %d detected device(s)",
                len(devices),
            )
            return None

        # Add common container edits for all devices.
        if include_all_devices:
            cdi_devices.append(
                ConfigDevice(
                    name="all",
                    container_edits=ConfigContainerEdits(
                        device_nodes=all_device_nodes,
                    ),
                ),
            )

        return Config(
            kind=kind,
            devices=cdi_devices,
        )
