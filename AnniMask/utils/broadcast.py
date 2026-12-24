import threading
from typing import Dict, Any


class BroadcastChannel:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._messages = {}
        return cls._instance

    def publish(self, client_id: int, data: Dict[str, Any]):
        """发布消息到广播通道"""
        with self._lock:
            self._messages[client_id] = data

    def get_messages(self) -> Dict[int, Dict]:
        """获取当前所有广播消息"""
        with self._lock:
            return self._messages.copy()

    def clear(self):
        """清空广播通道（每轮训练后调用）"""
        with self._lock:
            self._messages.clear()

