import unittest

import numpy as np

from app.windows_audio_capture import pcm_packet


class WindowsAudioPacketTests(unittest.TestCase):
    def test_mono_is_stereo_and_clipped(self):
        packet = pcm_packet(np.array([0.5, -2, 2, np.nan], dtype=np.float32))
        result = np.frombuffer(packet, dtype="<i2").reshape(-1, 2)
        np.testing.assert_array_equal(result, [[16384, 16384], [-32768, -32768],
                                               [32767, 32767], [0, 0]])

    def test_stereo_and_multichannel(self):
        stereo = np.frombuffer(pcm_packet(np.array([[0.5, -0.5]])), dtype="<i2")
        np.testing.assert_array_equal(stereo, [16384, -16384])
        surround = np.frombuffer(pcm_packet(np.array([[0.5, 0, 1, 0.5]])), dtype="<i2")
        np.testing.assert_array_equal(surround, [16384, 16384])

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            pcm_packet(np.empty((10, 0)))


if __name__ == "__main__":
    unittest.main()
