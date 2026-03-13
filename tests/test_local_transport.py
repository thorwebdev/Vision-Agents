"""Tests for LocalTransport audio/video I/O."""

import asyncio
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from getstream.video.rtc.track_util import AudioFormat, PcmData
from tests.base_test import BaseTest
from vision_agents.core.edge.events import AudioReceivedEvent
from vision_agents.core.edge.local_transport import (
    AudioInput,
    AudioOutput,
    LocalConnection,
    LocalOutputAudioTrack,
    LocalTransport,
    _get_camera_input_format,
)
from vision_agents.core.edge.types import Participant, User


class _FakeAudioOutput:
    """Minimal AudioOutput for testing (satisfies the protocol via duck typing)."""

    def __init__(self, sample_rate: int = 48000, channels: int = 2):
        self._sample_rate = sample_rate
        self._channels = channels
        self.started = False
        self.stopped = False
        self.written: list[np.ndarray] = []

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    def start(self) -> None:
        self.started = True

    def write(self, samples: np.ndarray) -> None:
        self.written.append(samples.copy())

    def stop(self) -> None:
        self.stopped = True


class _FakeAudioInput:
    """Minimal AudioInput for testing (satisfies the protocol via duck typing)."""

    def __init__(self, sample_rate: int = 48000, channels: int = 1):
        self._sample_rate = sample_rate
        self._channels = channels
        self.started = False
        self.stopped = False
        self._data: list[np.ndarray] = []

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    def enqueue(self, data: np.ndarray) -> None:
        self._data.append(data)

    def start(self) -> None:
        self.started = True

    def read(self) -> np.ndarray | None:
        if self._data:
            return self._data.pop(0)
        return None

    def stop(self) -> None:
        self.stopped = True


class _FakeAgent:
    """Minimal Agent stub for transport.join() calls."""

    def __init__(self) -> None:
        self.agent_user = User(id="test-agent", name="Test Agent")


def _make_transport(
    audio_input: _FakeAudioInput | None = None,
    audio_output: _FakeAudioOutput | None = None,
    **kwargs: object,
) -> LocalTransport:
    """Create a LocalTransport with fake audio backends."""
    return LocalTransport(
        audio_input=audio_input or _FakeAudioInput(),
        audio_output=audio_output or _FakeAudioOutput(),
        **kwargs,  # type: ignore[arg-type]
    )


class TestLocalOutputAudioTrack(BaseTest):
    """Tests for LocalOutputAudioTrack class."""

    async def test_create_output_audio_track(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        assert output.sample_rate == 48000
        assert output.channels == 2
        assert not track._stopped

    async def test_audio_track_start(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        assert track._running
        assert track._playback_thread is not None
        assert track._playback_thread.is_alive()
        assert output.started

        track.stop()

    async def test_audio_track_write(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        samples = np.array([100, 200, 300, 400], dtype=np.int16)
        pcm = PcmData(
            samples=samples,
            sample_rate=48000,
            format=AudioFormat.S16,
            channels=2,
        )

        await track.write(pcm)
        assert not track._queue.empty()

    async def test_audio_track_stop(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()
        track.stop()

        assert track._stopped
        assert not track._running
        assert output.stopped

    async def test_audio_track_flush(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        samples = np.array([100, 200, 300, 400], dtype=np.int16)
        pcm = PcmData(
            samples=samples,
            sample_rate=48000,
            format=AudioFormat.S16,
            channels=2,
        )
        await track.write(pcm)
        assert not track._queue.empty()

        await track.flush()
        assert track._queue.empty()

    async def test_playback_thread_processes_queue(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        test_data = np.array([100, 200, 300, 400, 500, 600, 700, 800], dtype=np.int16)
        track._queue.put(test_data)

        await asyncio.sleep(0.2)

        assert track._queue.empty()
        assert len(output.written) == 1

        track.stop()

    async def test_queue_has_max_size(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        assert track._queue.maxsize == 100

    async def test_resampling(self) -> None:
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        samples = np.array([100, 200, 300, 400], dtype=np.int16)
        pcm = PcmData(
            samples=samples,
            sample_rate=16000,
            format=AudioFormat.S16,
            channels=1,
        )

        await track.write(pcm)
        assert not track._queue.empty()


class TestLocalTransport(BaseTest):
    """Tests for LocalTransport class."""

    async def test_transport_with_custom_backends(self) -> None:
        fake_input = _FakeAudioInput(sample_rate=16000, channels=1)
        fake_output = _FakeAudioOutput(sample_rate=16000, channels=2)

        transport = LocalTransport(
            audio_input=fake_input,
            audio_output=fake_output,
        )

        assert transport._audio_input is fake_input
        assert transport._audio_output is fake_output
        assert transport._audio_input.sample_rate == 16000

    async def test_create_audio_track(self) -> None:
        transport = _make_transport()
        track = transport.create_audio_track(sample_rate=48000, stereo=True)

        assert track is not None
        assert track._audio_output is transport._audio_output

    async def test_join_starts_microphone(self) -> None:
        fake_input = _FakeAudioInput(sample_rate=48000)
        transport = _make_transport(audio_input=fake_input)

        connection = await transport.join(_FakeAgent())

        assert transport._running
        assert connection is not None
        assert fake_input.started

        await transport.close()

    async def test_close_stops_audio(self) -> None:
        fake_input = _FakeAudioInput(sample_rate=48000)
        transport = _make_transport(audio_input=fake_input)

        await transport.join(_FakeAgent())
        await transport.close()

        assert not transport._running
        assert fake_input.stopped

    async def test_publish_tracks_starts_output(self) -> None:
        transport = _make_transport()
        track = transport.create_audio_track()

        await transport.publish_tracks(track, None)

        assert track._running
        assert track._playback_thread is not None

        track.stop()

    async def test_authenticate_is_noop(self) -> None:
        transport = _make_transport()
        user = User(id="test", name="Test User")
        await transport.authenticate(user)

    async def test_add_track_subscriber_returns_none_for_unknown(self) -> None:
        transport = _make_transport()
        result = transport.add_track_subscriber("some-track-id")
        assert result is None

    async def test_add_track_subscriber_returns_video_track(self) -> None:
        with (
            patch("vision_agents.core.edge.local_transport.PYAV_AVAILABLE", True),
            patch("vision_agents.core.edge.local_transport.AIORTC_AVAILABLE", True),
        ):
            transport = _make_transport(video_device="0")
            transport.create_video_track()

            result = transport.add_track_subscriber("local-video")

            assert result is not None
            assert result._device == "0"

    async def test_create_conversation_returns_none(self) -> None:
        transport = _make_transport()
        user = User(id="test", name="Test")

        result = await transport.create_conversation(None, user, "instructions")
        assert result is None


class TestLocalConnection(BaseTest):
    """Tests for LocalConnection class."""

    async def test_idle_since_returns_zero(self) -> None:
        transport = _make_transport()
        connection = LocalConnection(transport)
        assert connection.idle_since() == 0.0

    async def test_wait_for_participant_returns_immediately(self) -> None:
        transport = _make_transport()
        connection = LocalConnection(transport)

        await asyncio.wait_for(
            connection.wait_for_participant(timeout=10.0), timeout=1.0
        )

    async def test_connection_close(self) -> None:
        fake_input = _FakeAudioInput(sample_rate=48000)
        transport = _make_transport(audio_input=fake_input)
        connection = await transport.join(_FakeAgent())

        await connection.close()
        assert not transport._running


class TestAudioReceivedEvent(BaseTest):
    """Tests for audio event emission."""

    async def test_emit_audio_event(self) -> None:
        transport = _make_transport()

        received_events: list[AudioReceivedEvent] = []

        @transport.events.subscribe
        async def on_audio(event: AudioReceivedEvent) -> None:
            received_events.append(event)

        data = np.array([[100], [200], [300], [400]], dtype=np.int16)
        transport._emit_audio_event(data)

        await asyncio.sleep(0.01)

        assert len(received_events) == 1
        event = received_events[0]
        assert event.pcm_data is not None
        assert event.participant is not None
        assert isinstance(event.participant, Participant)
        assert event.participant.user_id == "local-user"
        assert event.participant.id == "local-session"

    async def test_mic_polling_with_custom_input(self) -> None:
        fake_input = _FakeAudioInput(sample_rate=16000, channels=1)
        transport = _make_transport(audio_input=fake_input)

        received_events: list[AudioReceivedEvent] = []

        @transport.events.subscribe
        async def on_audio(event: AudioReceivedEvent) -> None:
            received_events.append(event)

        await transport.join(_FakeAgent())

        fake_input.enqueue(np.array([100, 200, 300], dtype=np.int16))
        await asyncio.sleep(0.3)

        assert len(received_events) >= 1
        event = received_events[0]
        assert event.pcm_data is not None
        assert event.pcm_data.sample_rate == 16000

        await transport.close()


class TestAudioProtocols(BaseTest):
    """Tests for AudioInput/AudioOutput protocol conformance."""

    def test_fake_input_satisfies_protocol(self) -> None:
        assert isinstance(_FakeAudioInput(), AudioInput)

    def test_fake_output_satisfies_protocol(self) -> None:
        assert isinstance(_FakeAudioOutput(), AudioOutput)

    def test_sounddevice_input_satisfies_protocol(self) -> None:
        from vision_agents.core.edge.local_transport import (
            SOUNDDEVICE_AVAILABLE,
            SoundDeviceInput,
        )

        if not SOUNDDEVICE_AVAILABLE:
            pytest.skip("sounddevice/PortAudio not available")

        sdi = SoundDeviceInput()
        assert isinstance(sdi, AudioInput)

    def test_sounddevice_output_satisfies_protocol(self) -> None:
        from vision_agents.core.edge.local_transport import (
            SOUNDDEVICE_AVAILABLE,
            SoundDeviceOutput,
        )

        if not SOUNDDEVICE_AVAILABLE:
            pytest.skip("sounddevice/PortAudio not available")

        sdo = SoundDeviceOutput()
        assert isinstance(sdo, AudioOutput)


class TestListAudioDevices(BaseTest):
    """Tests for the list_audio_devices utility."""

    def test_list_audio_devices_without_sounddevice(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from vision_agents.core.edge.local_devices import list_audio_devices

        with patch("vision_agents.core.edge.local_devices.sd", None):
            list_audio_devices()

        captured = capsys.readouterr()
        assert "sounddevice not installed" in captured.out


class TestLocalTransportVideo(BaseTest):
    """Tests for LocalTransport video functionality."""

    async def test_transport_with_video_device(self) -> None:
        transport = _make_transport(
            video_device="0",
            video_width=1280,
            video_height=720,
            video_fps=15,
        )

        assert transport._video_device == "0"
        assert transport._video_width == 1280
        assert transport._video_height == 720
        assert transport._video_fps == 15

    async def test_transport_without_video_device(self) -> None:
        transport = _make_transport()
        assert transport._video_device is None
        track = transport.create_video_track()
        assert track is None

    async def test_create_video_track_with_device(self) -> None:
        with (
            patch("vision_agents.core.edge.local_transport.PYAV_AVAILABLE", True),
            patch("vision_agents.core.edge.local_transport.AIORTC_AVAILABLE", True),
        ):
            transport = _make_transport(video_device="0")
            track = transport.create_video_track()

            assert track is not None
            assert track._device == "0"


class TestCameraEnumeration(BaseTest):
    """Tests for camera enumeration functions."""

    def test_list_cameras_returns_list(self) -> None:
        with (
            patch("vision_agents.core.edge.local_devices.PYAV_AVAILABLE", True),
            patch("subprocess.run") as run_stub,
            patch("platform.system", return_value="Darwin"),
        ):
            run_stub.return_value = MagicMock(
                stderr=(
                    "[AVFoundation video devices:]\n"
                    "[AVFoundation @ 0x1] [0] FaceTime HD Camera\n"
                    "[AVFoundation audio devices:]\n"
                )
            )

            from vision_agents.core.edge.local_devices import list_cameras

            cameras = list_cameras()
            assert isinstance(cameras, list)

    def test_get_camera_input_format_darwin(self) -> None:
        with patch("platform.system", return_value="Darwin"):
            assert _get_camera_input_format() == "avfoundation"

    def test_get_camera_input_format_linux(self) -> None:
        with patch("platform.system", return_value="Linux"):
            assert _get_camera_input_format() == "v4l2"

    def test_get_camera_input_format_windows(self) -> None:
        with patch("platform.system", return_value="Windows"):
            assert _get_camera_input_format() == "dshow"
