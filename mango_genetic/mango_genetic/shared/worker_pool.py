import logging
import pickle
import traceback
from collections import deque
from dataclasses import dataclass
from multiprocessing import Pipe, Process, current_process, parent_process
from multiprocessing.connection import wait
from time import monotonic
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)

CLOSE_SECONDS = 5


@dataclass
class Failure:
    """
    Result of a task that could not be finished.

    :param error: Exception that explains the reason
    :type error: Exception
    :param is_interrupted: If the process died or was stopped because it took too long
    :type is_interrupted: bool
    """

    error: Exception
    is_interrupted: bool = False

    def __getstate__(self) -> dict:
        """
        Get the values to send to another process, without the traceback.

        :return: The values, with an error that can always be sent
        :rtype: dict
        """
        return {**self.__dict__, "error": _make_portable(self.error)}


def can_start_processes() -> bool:
    """
    Check if this process is allowed to start others.

    :return: False in the daemonic processes of multiprocessing, True otherwise
    :rtype: bool
    """
    return not current_process().daemon


def _make_portable(error: Exception) -> Exception:
    """
    Get an exception that can be sent to another process.

    :param error: Exception that was raised
    :type error: Exception
    :return: The same exception, or another one with the same text if it can not be sent.
        It has the original traceback in a note
    :rtype: Exception
    """
    note = "In another process:\n" + "".join(traceback.format_exception(error))
    try:
        portable = pickle.loads(pickle.dumps(error))
    except Exception:
        portable = RuntimeError(f"{type(error).__name__}: {error}")
    portable.add_note(note)
    return portable


def _work(connection, handler: Any):
    """
    Do the tasks received from the main process until it says to stop, or it dies.

    :param connection: Connection with the main process
    :type connection: multiprocessing.connection.Connection
    :param handler: Object with the methods that do the tasks
    :type handler: Any
    """
    connection.send(None)
    main_process = parent_process().sentinel
    while True:
        if connection not in wait([connection, main_process]):
            return
        try:
            task = connection.recv()
        except EOFError:
            return
        if task is None:
            return
        method, item = task
        try:
            answer = pickle.dumps(getattr(handler, method)(item))
        except Exception as error:
            answer = pickle.dumps(Failure(error))
        connection.send_bytes(answer)


class _Worker:
    """
    Process that does one task at a time.

    :param handler: Object with the methods that do the tasks
    :type handler: Any
    """

    def __init__(self, handler: Any):
        self.connection, other_side = Pipe()
        self.process = Process(target=_work, args=(other_side, handler))
        self.process.start()
        other_side.close()
        self.is_ready = False
        self.position = None
        self.start_time = None

    def stop(self):
        """
        Stop the process, even if it is doing a task.
        """
        self.process.kill()
        self.process.join()
        self.connection.close()

    def ask_to_finish(self):
        """
        Send a message to finish the process if it is not doing any task.
        """
        if self.is_ready and self.position is None:
            try:
                self.connection.send(None)
            except OSError:
                pass

    def close(self):
        """
        Finish the process, waiting for it if it was asked to.
        """
        if self.is_ready and self.position is None:
            self.process.join(CLOSE_SECONDS)
        self.stop()


class WorkerPool:
    """
    Processes that do tasks, and that can be stopped if they take too long.

    If a process dies, or it is stopped, another one replaces it and only the task that
    it was doing is lost.

    :param number: Number of processes
    :type number: int
    :param handler: Object with the methods that do the tasks. Each process has a copy
    :type handler: Any
    """

    def __init__(self, number: int, handler: Any):
        self._handler = handler
        self._timeout = None
        self._workers = []
        try:
            for _ in range(number):
                self._workers.append(_Worker(handler))
        except BaseException:
            self.close()
            raise

    def close(self):
        """
        Finish all the processes. The tasks that have not finished are lost.
        """
        for worker in self._workers:
            worker.ask_to_finish()
        for worker in self._workers:
            worker.close()
        self._workers = []

    def map(
        self,
        method: str,
        items: list,
        deadline: Optional[float] = None,
        timeout: Optional[float] = None,
        is_failed: Optional[Callable] = None,
    ) -> list:
        """
        Do a task with each item.

        :param method: Name of the method of the handler, which receives an item
        :type method: str
        :param items: Items, which are started in this order
        :type items: list
        :param deadline: Time of the monotonic clock after which no item is started,
            except the first one
        :type deadline: float, optional
        :param timeout: Maximum time of each task, in seconds
        :type timeout: float, optional
        :param is_failed: Function that receives a result and returns if no more items
            have to be started because of it
        :type is_failed: Callable, optional
        :return: Result of each item in the same order, a Failure if it could not be
            finished, or None if it was not started
        :rtype: list
        :raises RuntimeError: If a process can not start
        """
        self._timeout = timeout
        results = [None] * len(items)
        pending = deque(range(len(items)))
        is_first = True
        while True:
            for slot, worker in enumerate(self._workers):
                if not pending:
                    break
                if not is_first and deadline is not None and monotonic() >= deadline:
                    pending.clear()
                    break
                if not worker.is_ready or worker.position is not None:
                    continue
                self._start_task(slot, method, items[pending[0]], pending[0])
                if self._workers[slot].position is not None:
                    pending.popleft()
                    is_first = False

            busy = [worker for worker in self._workers if worker.position is not None]
            if not busy and not pending:
                return results
            waiting = busy if not pending else self._workers
            ready = wait(
                [worker.connection for worker in waiting], self._get_wait_time(busy)
            )
            for slot, worker in enumerate(self._workers):
                if worker.connection in ready:
                    position = worker.position
                    self._receive(slot, results)
                    if position is None or is_failed is None:
                        continue
                    if is_failed(results[position]):
                        pending.clear()
                elif worker.position is not None and self._is_late(worker):
                    results[worker.position] = Failure(
                        TimeoutError(
                            f"The evaluation took more than {self._timeout:g} seconds"
                        ),
                        is_interrupted=True,
                    )
                    self._restart(slot)

    def _start_task(self, slot: int, method: str, item: Any, position: int):
        """
        Send a task to a process. If the process had died, it is replaced instead.

        :param slot: Position of the process
        :type slot: int
        :param method: Name of the method of the handler
        :type method: str
        :param item: Item to send
        :type item: Any
        :param position: Position of the item
        :type position: int
        """
        worker = self._workers[slot]
        try:
            worker.connection.send((method, item))
        except OSError:
            self._restart(slot)
            return
        worker.position = position
        worker.start_time = monotonic()

    def _receive(self, slot: int, results: list):
        """
        Receive the message of a process, or replace the process if it has died.

        :param slot: Position of the process
        :type slot: int
        :param results: List where the result of its task is stored
        :type results: list
        :raises RuntimeError: If the process died before being ready
        """
        worker = self._workers[slot]
        try:
            answer = worker.connection.recv()
        except (EOFError, OSError):
            worker.process.join()
            code = worker.process.exitcode
            if not worker.is_ready:
                raise RuntimeError(
                    f"A process could not start (exit code {code}). On Windows and "
                    f"macOS, the code that runs the genetic algorithm has to be inside "
                    f'if __name__ == "__main__"'
                )
            if worker.position is not None:
                results[worker.position] = Failure(
                    RuntimeError(f"The process died (exit code {code})"),
                    is_interrupted=True,
                )
            self._restart(slot)
            return
        if not worker.is_ready:
            worker.is_ready = True
            return
        results[worker.position] = answer
        worker.position = None

    def _restart(self, slot: int):
        """
        Replace a process with a new one.

        :param slot: Position of the process
        :type slot: int
        """
        self._workers[slot].stop()
        self._workers[slot] = _Worker(self._handler)

    def _is_late(self, worker: _Worker) -> bool:
        """
        Check if a process has exceeded the maximum time.

        :param worker: Process that is doing a task
        :type worker: _Worker
        :return: True if there is a maximum time and it has passed
        :rtype: bool
        """
        if self._timeout is None:
            return False
        return monotonic() - worker.start_time >= self._timeout

    def _get_wait_time(self, busy: list) -> Optional[float]:
        """
        Get how long to wait until the first task exceeds the maximum time.

        :param busy: Processes that are doing a task
        :type busy: list
        :return: Time in seconds, or None if there is no limit
        :rtype: float, optional
        """
        if self._timeout is None or not busy:
            return None
        first = min(worker.start_time for worker in busy)
        return max(0.0, first + self._timeout - monotonic())
