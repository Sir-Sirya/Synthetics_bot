# Python side of the TCP/WebRequest bridge to MT5
# src/socket_server.py
import socket
import json
import sys
from pathlib import Path

# Add project root to path to resolve config import cleanly
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

class TradingSocketServer:
    def __init__(self):
        self.ip = settings.SOCKET_IP
        self.port = settings.SOCKET_PORT
        self.server_socket = None
        self.client_socket = None
        self.client_address = None

    def start(self):
        """Initializes the TCP listener port and waits for the MT5 EA handshake."""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            self.server_socket.bind((self.ip, self.port))
            self.server_socket.listen(1)
            print(f"[TCP SERVER] Actively listening on {self.ip}:{self.port}")
        except Exception as e:
            print(f"[CRITICAL] Failed to bind server socket: {e}")
            sys.exit(1)

    def await_connection(self):
        """Blocks execution until the MT5 Expert Advisor completes the network handshake."""
        print("[TCP SERVER] Awaiting handshake from SyntheticEA.mq5...")
        self.client_socket, self.client_address = self.server_socket.accept()
        print(f"[TCP SERVER] Handshake established cleanly with: {self.client_address}")

    def send_payload(self, data_dict):
        """Serializes a dictionary to JSON string and appends the mandatory newline marker."""
        if not self.client_socket:
            print("[WARNING] Write attempt failed: No active client socket connection.")
            return False
            
        try:
            # Package structural data frame
            json_str = json.dumps(data_dict) + "\n"
            self.client_socket.sendall(json_str.encode('utf-8'))
            return True
        except (ConnectionResetError, BrokenPipeError):
            print("[TCP SERVER] Connection dropped by peer. Resetting transmission state...")
            self.client_socket.close()
            self.client_socket = None
            return False

    def close(self):
        """Gracefully closes all open network socket descriptors."""
        if self.client_socket:
            self.client_socket.close()
        if self.server_socket:
            self.server_socket.close()
        print("[TCP SERVER] Socket engine safely shut down.")

if __name__ == "__main__":
    # Rapid Standalone Infrastructure Diagnostic
    server = TradingSocketServer()
    server.start()
    try:
        server.await_connection()
        # Test loop transmission frame simulation
        import time
        while True:
            test_payload = {"hmm_state": "INITIALIZATION_TEST", "action": "HOLD", "target_tp_mean": 0.0}
            if not server.send_payload(test_payload):
                server.await_connection()
            time.sleep(5)
    except KeyboardInterrupt:
        server.close()