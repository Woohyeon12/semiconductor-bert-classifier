import os
from contextlib import contextmanager


@contextmanager
def single_writer(directory):
    with (directory / ".writer.lock").open("a+b") as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another worker is writing this output directory."
            ) from exc
        # Closing the file releases the OS lock, including after an interrupted process.
        yield
