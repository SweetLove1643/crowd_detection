"""Điểm vào ứng dụng DeepStream Crowd Detection."""
import logging
import signal
import sys

from PyQt5 import QtCore

from main_app.controller.main_controller import MainController

if __name__ == "__main__":
    app = QtCore.QCoreApplication(sys.argv)
    main_controller = MainController()

    def _handle_signal(signum, _frame):
        logging.getLogger("main").info("Received signal %s, stopping pipeline...", signum)
        main_controller.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    main_controller.start_pipeline()
    sys.exit(1 if main_controller.ds_controller.fatal_error else 0)
