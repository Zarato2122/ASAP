"""Unitree SDK2 transport for R1, imported only when real DDS is requested."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from .command import R1CommandEncoder, R1TargetBuffer, StaleTargetError
from .config import R1DeploymentConfig
from .safety import R1ControlState, R1SafetyController
from .state import R1StateBuffer, R1StateDecoder, R1StateValidationError


LOGGER = logging.getLogger(__name__)


class UnitreeR1Transport:
    """Owns LowState subscription and the optional 500 Hz LowCmd writer."""

    def __init__(
        self,
        config: R1DeploymentConfig,
        *,
        state_buffer: R1StateBuffer,
        target_buffer: R1TargetBuffer,
        safety: R1SafetyController,
        enable_commands: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.state_buffer = state_buffer
        self.target_buffer = target_buffer
        self.safety = safety
        self.enable_commands = enable_commands
        self.clock = clock
        self.encoder = R1CommandEncoder(config)
        self.crc: Any = None
        self.decoder: Optional[R1StateDecoder] = None
        self.low_cmd: Any = None
        self.publisher: Any = None
        self.subscriber: Any = None
        self.writer_thread: Any = None
        self.lowcmd_probe: Any = None
        self._connected = False

    def connect(self) -> None:
        if self._connected:
            raise RuntimeError("UnitreeR1Transport is already connected")
        try:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
                MotionSwitcherClient,
            )
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
            from unitree_sdk2py.utils.thread import RecurrentThread
        except ImportError as error:
            raise RuntimeError(
                "unitree_sdk2py is required for R1 DDS transport; offline components "
                "remain usable without it"
            ) from error

        if self.config.dds_interface:
            ChannelFactoryInitialize(
                self.config.dds_domain_id, self.config.dds_interface
            )
        else:
            ChannelFactoryInitialize(self.config.dds_domain_id)

        self.crc = CRC()
        self.decoder = R1StateDecoder(
            self.config, crc_calculator=self.crc.Crc, clock=self.clock
        )
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self._low_state_handler, 1)

        if self.enable_commands:
            self._release_motion_service(MotionSwitcherClient)
            external_lowcmd_seen = {"value": False}

            def detect_external_lowcmd(message: Any) -> None:
                del message
                external_lowcmd_seen["value"] = True

            self.lowcmd_probe = ChannelSubscriber("rt/lowcmd", LowCmd_)
            self.lowcmd_probe.Init(detect_external_lowcmd, 1)
            time.sleep(0.25)
            if external_lowcmd_seen["value"]:
                raise RuntimeError(
                    "Another process is publishing rt/lowcmd; refusing to start R1 control"
                )
            self.low_cmd = unitree_hg_msg_dds__LowCmd_()
            self.publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
            self.publisher.Init()
            self.writer_thread = RecurrentThread(
                interval=self.config.dds_write_dt,
                target=self._write_once,
                name="r1_lowcmd_writer",
            )
            self.writer_thread.Start()
        self._connected = True

    def close(self) -> None:
        if self.writer_thread is not None:
            self.writer_thread.Wait(1.0)
            self.writer_thread = None
        self._connected = False

    def _release_motion_service(self, client_class: Any) -> None:
        client = client_class()
        client.SetTimeout(5.0)
        client.Init()
        for _ in range(self.config.max_release_mode_attempts):
            status, result = client.CheckMode()
            if status != 0:
                raise RuntimeError(f"MotionSwitcher CheckMode failed with code {status}")
            if not result or not result.get("name"):
                return
            release_status, _ = client.ReleaseMode()
            if release_status != 0:
                raise RuntimeError(
                    f"MotionSwitcher ReleaseMode failed with code {release_status}"
                )
            time.sleep(1.0)
        raise RuntimeError("Motion service remained active after release attempts")

    def _low_state_handler(self, message: Any) -> None:
        if self.decoder is None:
            return
        try:
            snapshot = self.decoder.decode(message)
        except R1StateValidationError as error:
            LOGGER.warning("Rejected R1 LowState: %s", error)
            if self.safety.state in (
                R1ControlState.FIX_STAND,
                R1ControlState.POLICY,
            ):
                self.safety.fault(str(error))
            return
        self.state_buffer.update(snapshot)
        self.safety.on_valid_state(snapshot.received_at)

    def _write_once(self) -> None:
        try:
            self._write_once_checked()
        except Exception as error:
            self.safety.fault(f"LowCmd writer exception: {error}")
            LOGGER.exception("R1 LowCmd writer failed")

    def _write_once_checked(self) -> None:
        if not self.enable_commands or self.publisher is None or self.low_cmd is None:
            return
        snapshot = self.state_buffer.snapshot()
        now = self.clock()
        state = self.safety.evaluate(snapshot, now=now)
        if snapshot is None:
            return
        if now - snapshot.received_at > self.config.state_timeout_s:
            return

        if state in (R1ControlState.FIX_STAND, R1ControlState.POLICY):
            try:
                target = self.target_buffer.snapshot(
                    now=now, max_age_s=self.config.target_timeout_s
                )
            except StaleTargetError as error:
                self.safety.fault(str(error))
                target = None
            if target is not None and self.safety.state != R1ControlState.FAULT:
                self.encoder.encode_policy(
                    self.low_cmd, target, mode_machine=snapshot.mode_machine
                )
            else:
                self.encoder.encode_passive(
                    self.low_cmd,
                    snapshot.dof_pos,
                    mode_machine=snapshot.mode_machine,
                )
        elif state in (R1ControlState.PASSIVE, R1ControlState.FAULT):
            self.encoder.encode_passive(
                self.low_cmd, snapshot.dof_pos, mode_machine=snapshot.mode_machine
            )
        else:
            return

        self.encoder.finalize_crc(self.low_cmd, self.crc.Crc)
        self.publisher.Write(self.low_cmd)
