"""Thread d'acquisition : lit une DataSource et émet des blocs vers le thread principal."""

from PyQt6.QtCore import QThread, pyqtSignal

from a2m.core.sources.base import DataSource


class AcquisitionThread(QThread):
    """Exécute la boucle d'acquisition dans un thread dédié.

    Émet `block_ready` avec chaque bloc de `block_size` échantillons.
    La connexion Qt (QueuedConnection par défaut entre threads) garantit
    que le slot récepteur s'exécute dans le thread principal.
    """

    block_ready = pyqtSignal(object)  # ndarray(block_size, n_channels)
    source_exhausted = pyqtSignal()  # CsvReplaySource sans boucle arrivée en fin
    source_started = pyqtSignal()  # start() a abouti (connexion établie pour le matériel)
    failed = pyqtSignal(str)  # erreur de la source (connexion impossible ou perdue)

    def __init__(self, source: DataSource, block_size: int = 50) -> None:
        """
        Parameters
        ----------
        source:
            Source de données déjà configurée (non démarrée).
        block_size:
            Nombre d'échantillons par bloc émis. À 1 kHz, 50 ≈ 20 Hz d'émission.
        """
        super().__init__()
        self._source = source
        self._block_size = block_size

    def run(self) -> None:
        """Boucle principale : lit et émet jusqu'à l'interruption, l'épuisement ou une erreur.

        Une exception de la source (ex. hub éteint) ne tue pas le thread en
        silence : elle est émise par `failed`, puis le thread se termine.
        """
        try:
            self._source.start()
        except Exception as exc:
            self.failed.emit(str(exc))
            self._safe_stop()
            return
        self.source_started.emit()
        try:
            while not self.isInterruptionRequested():
                try:
                    block = self._source.read(self._block_size)
                except StopIteration:
                    self.source_exhausted.emit()
                    break
                except Exception as exc:
                    self.failed.emit(str(exc))
                    break
                self.block_ready.emit(block)
        finally:
            self._safe_stop()

    def _safe_stop(self) -> None:
        try:
            self._source.stop()
        except Exception:
            pass  # source déjà hors service : l'erreur d'origine a été signalée
