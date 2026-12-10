def test_recorder_start_stop_creates_file(tmp_path, monkeypatch):
    # Use stubbed sounddevice from conftest
    from voxd.core.recorder import AudioRecorder
    # Force non-chunked (simplify)
    rec = AudioRecorder(samplerate=16000, channels=1, record_chunked=False)
    rec.start_recording()
    # Simulate no incoming data; stop should still create an empty WAV
    out = rec.stop_recording(preserve=False)
    assert out.exists()



def test_overlapping_chunked_recordings_keep_separate_files():
    # Two voxd processes recording at once (tray + CLI, or a test run during a
    # live recording) used to write the same voxd_temp/chunk_0001.wav, so the
    # first one stopped deleted the other's audio and the second stop raised
    # FileNotFoundError.
    from voxd.core.recorder import AudioRecorder

    a = AudioRecorder(record_chunked=True)
    b = AudioRecorder(record_chunked=True)
    a.start_recording()
    b.start_recording()

    assert b.stop_recording(preserve=False).exists()
    assert a.stop_recording(preserve=False).exists()


def test_chunked_recording_leaves_no_chunk_folders_behind():
    from voxd.core.recorder import AudioRecorder

    rec = AudioRecorder(record_chunked=True)
    rec.start_recording()
    rec.stop_recording(preserve=False)

    assert [p.name for p in rec.temp_dir.iterdir()] == ["last_recording.wav"]
