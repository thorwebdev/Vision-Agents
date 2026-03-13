"""Tests for LocalTransport audio/video I/O."""

import asyncio
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from getstream.video.rtc.track_util import AudioFormat, PcmData
from tests.base_test import BaseTest


@pytest.fixture(autouse=True)
def mock_sounddevice():
    """Mock sounddevice module for CI compatibility."""
    mock_sd = MagicMock()
    mock_sd.CallbackFlags = MagicMock()
    mock_sd.PortAudioError = type("PortAudioError", (Exception,), {})

    mock_input_stream = MagicMock()
    mock_input_stream.start = MagicMock()
    mock_input_stream.stop = MagicMock()
    mock_input_stream.close = MagicMock()
    mock_sd.InputStream.return_value = mock_input_stream

    mock_output_stream = MagicMock()
    mock_output_stream.start = MagicMock()
    mock_output_stream.stop = MagicMock()
    mock_output_stream.close = MagicMock()
    mock_sd.OutputStream.return_value = mock_output_stream

    mock_sd.query_devices.return_value = "Test Device List"
    mock_sd.default = MagicMock()
    mock_sd.default.device = [0, 1]

    with patch.dict("sys.modules", {"sounddevice": mock_sd}):
        yield mock_sd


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


@pytest.fixture
def mock_av():
    """Mock av (PyAV) module for CI compatibility."""
    mock_av_module = MagicMock()

    # Mock VideoFrame
    mock_frame = MagicMock()
    mock_frame.pts = 0
    mock_frame.time_base = MagicMock()
    mock_frame.width = 640
    mock_frame.height = 480

    # Mock stream
    mock_stream = MagicMock()

    # Mock container
    mock_container = MagicMock()
    mock_container.streams.video = [mock_stream]
    mock_container.demux.return_value = [[mock_frame]]

    mock_av_module.open.return_value = mock_container
    mock_av_module.VideoFrame.return_value = mock_frame
    mock_av_module.Fraction = MagicMock()

    return mock_av_module


@pytest.fixture
def mock_aiortc():
    """Mock aiortc module for CI compatibility."""
    mock_aiortc_module = MagicMock()

    # Mock VideoStreamTrack base class
    mock_video_stream_track = MagicMock()
    mock_aiortc_module.VideoStreamTrack = mock_video_stream_track

    return mock_aiortc_module


class TestLocalOutputAudioTrack(BaseTest):
    """Tests for LocalOutputAudioTrack class."""

    async def test_create_output_audio_track(self, mock_sounddevice):
        """Test creating an output audio track."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        assert output.sample_rate == 48000
        assert output.channels == 2
        assert not track._stopped

    async def test_audio_track_start(self, mock_sounddevice):
        """Test starting the audio output stream."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        assert track._running
        assert track._playback_thread is not None
        assert track._playback_thread.is_alive()
        assert output.started

        # Clean up
        track.stop()

    async def test_audio_track_write(self, mock_sounddevice):
        """Test writing PCM data to the track."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        # Create test PCM data
        samples = np.array([100, 200, 300, 400], dtype=np.int16)
        pcm = PcmData(
            samples=samples,
            sample_rate=48000,
            format=AudioFormat.S16,
            channels=2,
        )

        await track.write(pcm)

        # Verify data was queued
        assert not track._queue.empty()

    async def test_audio_track_stop(self, mock_sounddevice):
        """Test stopping the audio track."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()
        track.stop()

        assert track._stopped
        assert not track._running
        assert output.stopped

    async def test_audio_track_flush(self, mock_sounddevice):
        """Test flushing the audio track clears the queue."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        # Add some data to the queue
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

    async def test_audio_track_playback_thread_processes_queue(self, mock_sounddevice):
        """Test that the playback thread processes queued data."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        # Put data in the queue
        test_data = np.array([100, 200, 300, 400, 500, 600, 700, 800], dtype=np.int16)
        track._queue.put(test_data)

        # Give the playback thread time to process
        await asyncio.sleep(0.2)

        # Queue should be empty after processing
        assert track._queue.empty()
        assert len(output.written) == 1

        track.stop()

    async def test_audio_track_queue_has_max_size(self, mock_sounddevice):
        """Test that the audio queue has a max size to prevent memory buildup."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)

        # Queue should have a max size
        assert track._queue.maxsize == 100

    async def test_audio_track_resampling(self, mock_sounddevice):
        """Test that PCM data is resampled when needed."""
        from vision_agents.core.edge.local_transport import LocalOutputAudioTrack

        # Create track with 48kHz stereo output
        output = _FakeAudioOutput(sample_rate=48000, channels=2)
        track = LocalOutputAudioTrack(audio_output=output)
        track.start()

        # Write 16kHz mono data
        samples = np.array([100, 200, 300, 400], dtype=np.int16)
        pcm = PcmData(
            samples=samples,
            sample_rate=16000,
            format=AudioFormat.S16,
            channels=1,
        )

        await track.write(pcm)

        # Verify data was queued (resampling is handled by PcmData.resample)
        assert not track._queue.empty()


class TestLocalTransport(BaseTest):
    """Tests for LocalTransport class."""

    async def test_transport_initialization(self, mock_sounddevice):
        """Test LocalTransport initializes correctly."""
        from vision_agents.core.edge.local_transport import LocalTransport

        transport = LocalTransport(
            sample_rate=48000,
            input_channels=1,
            output_channels=2,
        )

        assert transport._audio_input.sample_rate == 48000
        assert transport._audio_input.channels == 1
        assert transport._audio_output.channels == 2
        assert not transport._running

    async def test_transport_with_custom_backends(self, mock_sounddevice):
        """Test LocalTransport with custom audio backends."""
        from vision_agents.core.edge.local_transport import LocalTransport

        fake_input = _FakeAudioInput(sample_rate=16000, channels=1)
        fake_output = _FakeAudioOutput(sample_rate=16000, channels=2)

        transport = LocalTransport(
            audio_input=fake_input,
            audio_output=fake_output,
        )

        assert transport._audio_input is fake_input
        assert transport._audio_output is fake_output
        assert transport._audio_input.sample_rate == 16000

    async def test_create_audio_track(self, mock_sounddevice):
        """Test creating an output audio track via transport."""
        from vision_agents.core.edge.local_transport import LocalTransport

        transport = LocalTransport()
        track = transport.create_audio_track(sample_rate=48000, stereo=True)

        assert track is not None
        assert track._audio_output is transport._audio_output

    async def test_join_starts_microphone(self, mock_sounddevice):
        """Test that join() starts microphone capture."""
        from vision_agents.core.edge.local_transport import LocalTransport

        fake_input = _FakeAudioInput(sample_rate=48000)
        transport = LocalTransport(audio_input=fake_input)

        mock_agent = MagicMock()
        mock_agent.agent_user = MagicMock()

        connection = await transport.join(mock_agent)

        assert transport._running
        assert connection is not None
        assert fake_input.started

        # Cleanup
        await transport.close()

    async def test_close_stops_audio(self, mock_sounddevice):
        """Test that close() stops all audio."""
        from vision_agents.core.edge.local_transport import LocalTransport

        fake_input = _FakeAudioInput(sample_rate=48000)
        transport = LocalTransport(audio_input=fake_input)

        mock_agent = MagicMock()
        await transport.join(mock_agent)

        await transport.close()

        assert not transport._running
        assert fake_input.stopped

    async def test_publish_tracks_starts_output(self, mock_sounddevice):
        """Test that publish_tracks starts the audio output."""
        from vision_agents.core.edge.local_transport import LocalTransport

        transport = LocalTransport()
        track = transport.create_audio_track()

        await transport.publish_tracks(track, None)

        assert track._running
        assert track._playback_thread is not None

        # Clean up
        track.stop()

    async def test_authenticate_is_noop(self, mock_sounddevice):
        """Test that authenticate is a no-op."""
        from vision_agents.core.edge.local_transport import LocalTransport
        from vision_agents.core.edge.types import User

        transport = LocalTransport()
        user = User(id="test", name="Test User")

        # Should not raise
        await transport.authenticate(user)

    async def test_add_track_subscriber_returns_none_for_unknown(
        self, mock_sounddevice
    ):
        """Test that add_track_subscriber returns None for unknown track IDs."""
        from vision_agents.core.edge.local_transport import LocalTransport

        transport = LocalTransport()
        result = transport.add_track_subscriber("some-track-id")

        assert result is None

    async def test_add_track_subscriber_returns_video_track(
        self, mock_sounddevice, mock_av
    ):
        """Test that add_track_subscriber returns video track for local-video."""
        with patch.dict("sys.modules", {"av": mock_av}):
            with patch("vision_agents.core.edge.local_transport.PYAV_AVAILABLE", True):
                with patch(
                    "vision_agents.core.edge.local_transport.AIORTC_AVAILABLE", True
                ):
                    from vision_agents.core.edge.local_transport import LocalTransport

                    transport = LocalTransport(video_device="0")
                    transport.create_video_track()

                    result = transport.add_track_subscriber("local-video")

                    assert result is not None
                    assert result._device == "0"

    async def test_create_conversation_returns_none(self, mock_sounddevice):
        """Test that create_conversation returns None."""
        from vision_agents.core.edge.local_transport import LocalTransport
        from vision_agents.core.edge.types import User

        transport = LocalTransport()
        user = User(id="test", name="Test")

        result = await transport.create_conversation(None, user, "instructions")

        assert result is None


class TestLocalConnection(BaseTest):
    """Tests for LocalConnection class."""

    async def test_idle_since_returns_zero(self, mock_sounddevice):
        """Test that idle_since always returns 0."""
        from vision_agents.core.edge.local_transport import (
            LocalTransport,
            LocalConnection,
        )

        transport = LocalTransport()
        connection = LocalConnection(transport)

        assert connection.idle_since() == 0.0

    async def test_wait_for_participant_returns_immediately(self, mock_sounddevice):
        """Test that wait_for_participant returns immediately."""
        from vision_agents.core.edge.local_transport import (
            LocalTransport,
            LocalConnection,
        )

        transport = LocalTransport()
        connection = LocalConnection(transport)

        # Should not block
        await asyncio.wait_for(
            connection.wait_for_participant(timeout=10.0), timeout=1.0
        )

    async def test_connection_close(self, mock_sounddevice):
        """Test closing the connection stops audio."""
        from vision_agents.core.edge.local_transport import LocalTransport

        fake_input = _FakeAudioInput(sample_rate=48000)
        transport = LocalTransport(audio_input=fake_input)
        mock_agent = MagicMock()
        connection = await transport.join(mock_agent)

        await connection.close()

        assert not transport._running


class TestAudioReceivedEvent(BaseTest):
    """Tests for audio event emission."""

    async def test_emit_audio_event(self, mock_sounddevice):
        """Test that _emit_audio_event emits AudioReceivedEvent."""
        from vision_agents.core.edge.local_transport import LocalTransport
        from vision_agents.core.edge.events import AudioReceivedEvent
        from vision_agents.core.edge.types import Participant

        transport = LocalTransport()

        received_events: list[AudioReceivedEvent] = []

        @transport.events.subscribe
        async def on_audio(event: AudioReceivedEvent):
            received_events.append(event)

        mock_data = np.array([[100], [200], [300], [400]], dtype=np.int16)
        transport._emit_audio_event(mock_data)

        await asyncio.sleep(0.01)

        assert len(received_events) == 1
        event = received_events[0]
        assert event.pcm_data is not None
        assert event.participant is not None
        assert isinstance(event.participant, Participant)
        assert event.participant.user_id == "local-user"
        assert event.participant.id == "local-session"

    async def test_mic_polling_with_custom_input(self, mock_sounddevice):
        """Test that the mic polling loop reads from a custom AudioInput."""
        from vision_agents.core.edge.local_transport import LocalTransport
        from vision_agents.core.edge.events import AudioReceivedEvent

        fake_input = _FakeAudioInput(sample_rate=16000, channels=1)
        transport = LocalTransport(audio_input=fake_input)

        received_events: list[AudioReceivedEvent] = []

        @transport.events.subscribe
        async def on_audio(event: AudioReceivedEvent):
            received_events.append(event)

        mock_agent = MagicMock()
        await transport.join(mock_agent)

        # Enqueue some audio data for the polling loop to pick up
        fake_input.enqueue(np.array([100, 200, 300], dtype=np.int16))

        # Give the polling loop time to process
        await asyncio.sleep(0.3)

        assert len(received_events) >= 1
        event = received_events[0]
        assert event.pcm_data is not None
        assert event.pcm_data.sample_rate == 16000

        await transport.close()


class TestAudioProtocols(BaseTest):
    """Tests for AudioInput/AudioOutput protocol conformance."""

    def test_fake_input_satisfies_protocol(self, mock_sounddevice):
        """Test that _FakeAudioInput satisfies the AudioInput protocol."""
        from vision_agents.core.edge.local_transport import AudioInput

        fake = _FakeAudioInput()
        assert isinstance(fake, AudioInput)

    def test_fake_output_satisfies_protocol(self, mock_sounddevice):
        """Test that _FakeAudioOutput satisfies the AudioOutput protocol."""
        from vision_agents.core.edge.local_transport import AudioOutput

        fake = _FakeAudioOutput()
        assert isinstance(fake, AudioOutput)

    def test_sounddevice_input_satisfies_protocol(self, mock_sounddevice):
        """Test that SoundDeviceInput satisfies the AudioInput protocol."""
        from vision_agents.core.edge.local_transport import (
            AudioInput,
            SoundDeviceInput,
        )

        sdi = SoundDeviceInput()
        assert isinstance(sdi, AudioInput)

    def test_sounddevice_output_satisfies_protocol(self, mock_sounddevice):
        """Test that SoundDeviceOutput satisfies the AudioOutput protocol."""
        from vision_agents.core.edge.local_transport import (
            AudioOutput,
            SoundDeviceOutput,
        )

        sdo = SoundDeviceOutput()
        assert isinstance(sdo, AudioOutput)


class TestListAudioDevices(BaseTest):
    """Tests for the list_audio_devices utility."""

    def test_list_audio_devices(self, mock_sounddevice, capsys):
        """Test listing audio devices."""
        from vision_agents.core.edge.local_devices import list_audio_devices

        list_audio_devices()

        captured = capsys.readouterr()
        assert "Available audio devices" in captured.out
        mock_sounddevice.query_devices.assert_called_once()


class TestLocalVideoTrack(BaseTest):
    """Tests for LocalVideoTrack class."""

    async def test_video_track_initialization(self, mock_sounddevice, mock_av):
        """Test creating a video track."""
        with patch.dict("sys.modules", {"av": mock_av}):
            with patch("vision_agents.core.edge.local_transport.PYAV_AVAILABLE", True):
                with patch(
                    "vision_agents.core.edge.local_transport.AIORTC_AVAILABLE", True
                ):
                    from vision_agents.core.edge.local_transport import (
                        LocalVideoTrack,
                    )

                    track = LocalVideoTrack(device="0", width=640, height=480, fps=30)

                    assert track._device == "0"
                    assert track._width == 640
                    assert track._height == 480
                    assert track._fps == 30
                    assert not track._started
                    assert not track._stopped

    async def test_video_track_stop(self, mock_sounddevice, mock_av):
        """Test stopping a video track."""
        with patch.dict("sys.modules", {"av": mock_av}):
            with patch("vision_agents.core.edge.local_transport.PYAV_AVAILABLE", True):
                with patch(
                    "vision_agents.core.edge.local_transport.AIORTC_AVAILABLE", True
                ):
                    from vision_agents.core.edge.local_transport import (
                        LocalVideoTrack,
                    )

                    track = LocalVideoTrack(device="0")
                    track._container = mock_av.open.return_value

                    track.stop()

                    assert track._stopped
                    assert track._container is None


class TestLocalTransportVideo(BaseTest):
    """Tests for LocalTransport video functionality."""

    async def test_transport_with_video_device(self, mock_sounddevice):
        """Test LocalTransport initializes with video device."""
        from vision_agents.core.edge.local_transport import LocalTransport

        transport = LocalTransport(
            sample_rate=48000,
            video_device="0",
            video_width=1280,
            video_height=720,
            video_fps=15,
        )

        assert transport._video_device == "0"
        assert transport._video_width == 1280
        assert transport._video_height == 720
        assert transport._video_fps == 15

    async def test_transport_without_video_device(self, mock_sounddevice):
        """Test LocalTransport without video device returns None for video track."""
        from vision_agents.core.edge.local_transport import LocalTransport

        transport = LocalTransport()

        assert transport._video_device is None
        track = transport.create_video_track()
        assert track is None

    async def test_create_video_track_with_device(self, mock_sounddevice, mock_av):
        """Test creating a video track when device is configured."""
        with patch.dict("sys.modules", {"av": mock_av}):
            with patch("vision_agents.core.edge.local_transport.PYAV_AVAILABLE", True):
                with patch(
                    "vision_agents.core.edge.local_transport.AIORTC_AVAILABLE", True
                ):
                    from vision_agents.core.edge.local_transport import (
                        LocalTransport,
                    )

                    transport = LocalTransport(video_device="0")
                    track = transport.create_video_track()

                    assert track is not None
                    assert track._device == "0"


class TestCameraEnumeration(BaseTest):
    """Tests for camera enumeration functions."""

    def test_list_cameras_returns_list(self, mock_sounddevice):
        """Test that list_cameras returns a list."""
        with patch("vision_agents.core.edge.local_devices.PYAV_AVAILABLE", True):
            with patch("subprocess.run") as mock_run:
                mock_run.return_value = MagicMock(
                    stderr="[AVFoundation video devices:]\n"
                    "[AVFoundation @ 0x1] [0] FaceTime HD Camera\n"
                    "[AVFoundation audio devices:]\n"
                )

                from vision_agents.core.edge.local_devices import list_cameras

                with patch("platform.system", return_value="Darwin"):
                    cameras = list_cameras()

                assert isinstance(cameras, list)

    def test_get_camera_input_format_darwin(self, mock_sounddevice):
        """Test camera input format for macOS."""
        from vision_agents.core.edge.local_transport import (
            _get_camera_input_format,
        )

        with patch("platform.system", return_value="Darwin"):
            assert _get_camera_input_format() == "avfoundation"

    def test_get_camera_input_format_linux(self, mock_sounddevice):
        """Test camera input format for Linux."""
        from vision_agents.core.edge.local_transport import (
            _get_camera_input_format,
        )

        with patch("platform.system", return_value="Linux"):
            assert _get_camera_input_format() == "v4l2"

    def test_get_camera_input_format_windows(self, mock_sounddevice):
        """Test camera input format for Windows."""
        from vision_agents.core.edge.local_transport import (
            _get_camera_input_format,
        )

        with patch("platform.system", return_value="Windows"):
            assert _get_camera_input_format() == "dshow"
