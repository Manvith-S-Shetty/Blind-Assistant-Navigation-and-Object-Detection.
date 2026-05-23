"""
Audio feedback module for Blind Assistant Navigation System.
Handles text-to-speech synthesis running in a dedicated background thread.
Uses a priority queue with per-message cooldowns to prevent speech spam.

Key design decisions:
- pyttsx3 engine is created AND used only inside the worker thread.
  On Windows, pyttsx3 uses COM objects which are apartment-threaded;
  creating the engine in one thread and calling runAndWait in another
  causes silent failures or crashes. Keeping everything in a single
  dedicated thread avoids this entirely.
- The worker drains stale messages from the queue before speaking,
  so if detection frames pile up messages faster than TTS can speak,
  only the most recent high-priority message is spoken.
"""

import threading
import queue
import time
import logging
import sys
import platform

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pre-import Windows COM dependencies in the MAIN thread.
# pyttsx3 on Windows uses SAPI5 which depends on comtypes. Python's import
# machinery can block or fail inside daemon threads, so we eagerly import
# everything pyttsx3 will need right here at module load time.
# ---------------------------------------------------------------------------
if platform.system() == "Windows":
    try:
        import comtypes                   # noqa: F401
        import comtypes.client            # noqa: F401
        logger.info("comtypes pre-imported successfully.")
    except ImportError:
        logger.warning("comtypes not installed — pyttsx3 SAPI5 driver will fail.")

try:
    import pyttsx3
    # Force pyttsx3 to resolve its driver module NOW (main thread)
    _test_engine = pyttsx3.init()
    _test_engine.stop()
    del _test_engine
    _PYTTSX3_AVAILABLE = True
    logger.info("pyttsx3 verified OK.")
except Exception as exc:
    _PYTTSX3_AVAILABLE = False
    logger.warning("pyttsx3 unavailable (%s). Audio feedback will be disabled.", exc)


class AudioFeedbackManager:
    """Thread-safe, non-blocking voice feedback manager."""

    def __init__(self, voice_rate: int = 155, voice_volume: float = 0.9):
        self._voice_rate = voice_rate
        self._voice_volume = voice_volume

        # Thread communication
        self._message_queue: queue.Queue = queue.Queue(maxsize=50)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Cooldown tracking — keyed by (priority, normalised_message)
        self._last_spoken: dict[tuple, float] = {}
        self._cooldowns = {
            1: 2.0,   # Emergency  — speak every 2 s when danger is present
            2: 4.0,   # Navigation — new instruction every 4 s
            3: 12.0,  # Info       — "path clear" no more than every 12 s
        }

        # Status flags readable from the main thread
        self.voice_ready = False
        self.is_muted = False
        self.last_spoken_text: str = ""  # Last message actually spoken (for UI display)

        # Start the background worker
        self._thread = threading.Thread(target=self._worker, name="AudioWorker", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Public API (called from the Streamlit / main thread)
    # ------------------------------------------------------------------

    def speak(self, message: str, priority: int = 3) -> None:
        """
        Enqueue a message to be spoken.

        Args:
            message:  The text to speak.
            priority: 1 = emergency, 2 = navigation, 3 = informational.
        """
        if not _PYTTSX3_AVAILABLE or self._stop_event.is_set() or self.is_muted:
            return

        # Pre-filter by cooldown on the caller side.
        key = (priority, message.strip().lower())
        now = time.time()
        cooldown = self._cooldowns.get(priority, 5.0)
        
        with self._lock:
            if (now - self._last_spoken.get(key, 0.0)) < cooldown:
                return
            # Optimistically update the cooldown immediately so we don't
            # flood the queue with identical messages while the worker is busy speaking.
            self._last_spoken[key] = now

        # Drop oldest message if the queue is full (non-blocking put)
        try:
            self._message_queue.put_nowait((priority, now, message))
        except queue.Full:
            try:
                self._message_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._message_queue.put_nowait((priority, now, message))
            except queue.Full:
                pass

    def stop(self) -> None:
        """Signal the worker to shut down and wait for it."""
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # Background worker (runs in its own thread)
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        """Dedicated thread: owns the pyttsx3 engine from init to teardown."""
        
        # VERY IMPORTANT FOR WINDOWS: Initialize COM in this background thread
        try:
            import pythoncom
            pythoncom.CoInitialize()
            logger.info("COM CoInitialize called in worker thread.")
        except ImportError:
            pass
        except Exception as e:
            logger.error("COM CoInitialize failed: %s", e)

        engine = None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._voice_rate)
            engine.setProperty("volume", self._voice_volume)
            self.voice_ready = True
            logger.info("Voice engine initialised successfully.")
        except Exception as exc:
            logger.error("Failed to initialise pyttsx3 engine: %s", exc)
            self.voice_ready = False
            return  # Nothing more we can do

        while not self._stop_event.is_set():
            try:
                # Wait for a message (with timeout so we can check the stop event)
                try:
                    priority, timestamp, message = self._message_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                # --- drain the queue and keep only the highest-priority msg ---
                best = (priority, timestamp, message)
                while not self._message_queue.empty():
                    try:
                        item = self._message_queue.get_nowait()
                        if item[0] < best[0]:      # lower number = higher priority
                            best = item
                        elif item[0] == best[0] and item[1] > best[1]:
                            best = item             # same priority, newer wins
                    except queue.Empty:
                        break
                priority, timestamp, message = best

                # Cooldown check (double-check inside the worker)
                key = (priority, message.strip().lower())
                now = time.time()
                cooldown = self._cooldowns.get(priority, 5.0)
                with self._lock:
                    if (now - self._last_spoken.get(key, 0.0)) < cooldown and self._last_spoken.get(key, 0.0) != timestamp:
                        continue

                # Speak
                self.last_spoken_text = message  # update readable UI field
                engine.say(message)
                engine.runAndWait()
                
                # Update cooldown again after speaking finishes, so the timer
                # starts from the END of the speech, not the beginning.
                with self._lock:
                    self._last_spoken[key] = time.time()

            except Exception as exc:
                logger.error("Audio worker error during speech: %s", exc)
                # Attempt to recover the engine if SAPI5 crashes
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", self._voice_rate)
                    engine.setProperty("volume", self._voice_volume)
                    logger.info("Engine recovered.")
                except Exception as rec_exc:
                    logger.error("Engine recovery failed: %s", rec_exc)
                time.sleep(1.0)

        # Cleanup
        try:
            engine.stop()
        except Exception:
            pass
            
        try:
            import pythoncom
            pythoncom.CoUninitialize()
        except:
            pass
