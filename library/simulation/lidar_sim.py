import numpy as np
class NDArray:  # stub - no runtime dependency on nptyping
    def __class_getitem__(cls, _): return cls

from lidar import Lidar
import racecar_utils as rc_utils


class LidarSim(Lidar):
    # Large enough for any single-datagram scan, so a longer scan from a newer
    # RacecarSim is not silently truncated to the first _NUM_SAMPLES values
    __MAX_REPLY_BYTES: int = 65535

    def __init__(self, racecar) -> None:
        self.__racecar = racecar
        self.__ranges: NDArray[1080, np.float32]
        self.__is_current: bool = False
        self.__mismatch_warned: bool = False

    def get_samples(self) -> NDArray[1080, np.float32]:
        if not self.__is_current:
            self.__racecar._RacecarSim__send_header(
                self.__racecar.Header.lidar_get_samples
            )
            raw_bytes: bytes = self.__racecar._RacecarSim__receive_data(
                self.__MAX_REPLY_BYTES
            )
            self.__ranges = self.__to_samples(raw_bytes)
            self.__is_current = True
        return self.__ranges

    def get_samples_async(self) -> NDArray[1080, np.float32]:
        self.__racecar._RacecarSim__send_header(
            self.__racecar.Header.lidar_get_samples, True
        )
        raw_bytes: bytes = self.__racecar._RacecarSim__receive_data(
            self.__MAX_REPLY_BYTES
        )
        return self.__to_samples(raw_bytes)

    def __to_samples(self, raw_bytes: bytes) -> NDArray[1080, np.float32]:
        """
        Converts a scan from RacecarSim to _NUM_SAMPLES float32 distances.

        A RacecarSim from a different release than this library can send another
        number of samples (720 up to v2.9.1, 1080 from v2.9.2). The samples always
        cover 360 degrees, so they are resampled to _NUM_SAMPLES (nearest sample, so
        0.0 "no data" values are kept, never blended) and every index keeps its angle.
        """
        expected = self._NUM_SAMPLES
        received = len(raw_bytes) // 4
        if len(raw_bytes) == expected * 4:
            return np.frombuffer(raw_bytes, dtype=np.float32)

        if not self.__mismatch_warned:
            self.__mismatch_warned = True
            rc_utils.print_warning(
                f">> Warning: RacecarSim sent {received} LIDAR samples, but this "
                f"racecar_core expects {expected}. RacecarSim and the Python library "
                "come from different releases. The scan was resampled to "
                f"{expected} samples, so rc.lidar keeps working, but update both: "
                "close RacecarSim, run 'bash ~/racecar-neo-installer/racecar-student/"
                "scripts/update.sh' and choose 'sim', then run it again and choose "
                "'library'."
            )

        if received == 0:
            return np.zeros(expected, dtype=np.float32)
        samples = np.frombuffer(raw_bytes[: received * 4], dtype=np.float32)
        indices = np.rint(np.arange(expected) * (received / expected)).astype(int)
        return samples[indices % received]

    def __update(self) -> None:
        self.__is_current = False
