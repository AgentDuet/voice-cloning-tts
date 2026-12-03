"""voice_id from the /tts/{voice_id}/{sr} route must never reach a path outside TTS_VOICE_DIR."""

import os

import pytest


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    os.environ["TTS_VOICE_DIR"] = str(tmp_path_factory.mktemp("voices"))
    import server  # creates TTS_VOICE_DIR on import; the model loads only at startup

    return server


def test_accepts_server_generated_ids(server):
    folder = server.safe_voice_folder("0a1b2c3d")
    assert folder == os.path.join(os.path.realpath(server.Config.VOICE_DIR), "0a1b2c3d")


@pytest.mark.parametrize(
    "voice_id",
    [
        "../../etc",
        "..",
        ".",
        "",
        "/etc/passwd",
        "0a1b2c3d/../../x",
        "0a1b2c3d\n",  # re's "$" matches before a trailing newline; fullmatch does not
        "0A1B2C3D",
        "0a1b2c3",
        "0a1b2c3de",
    ],
)
def test_rejects_anything_else(server, voice_id):
    assert not server.is_valid_voice_id(voice_id)
    with pytest.raises(ValueError):
        server.safe_voice_folder(voice_id)


def test_rejects_symlink_out_of_voice_dir(server, tmp_path):
    link = os.path.join(server.Config.VOICE_DIR, "deadbeef")
    os.symlink(tmp_path, link)
    try:
        with pytest.raises(ValueError):
            server.safe_voice_folder("deadbeef")
    finally:
        os.remove(link)
